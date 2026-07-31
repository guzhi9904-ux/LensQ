import torch
import torch.nn as nn
from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_opt_layer import QuantOPTDecoderLayer
from models.int_falcon_layer import QuantFalconDecoderLayer
from models.int_qwen2_layer import QuantQwen2DecoderLayer
from quantize.int_linear import QuantLinear
from contextlib import nullcontext
import copy
import math
import utils
import os
import sys
import pdb
import gc
from quantize.utils import let_parameters, lwc_parameters, get_omni_parameters,\
                            omni_state_dict, register_scales_and_zeros,smooth_and_quant_temporary,\
                            smooth_and_quant_inplace,clear_temp_variable,set_quant_state
try:
    import auto_gptq.nn_modules.qlinear.qlinear_cuda as qlinear_cuda
    import auto_gptq.nn_modules.qlinear.qlinear_triton as qlinear_triton
except:
    print("auto_gptq is required for real quantization")



def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, QuantLinear)}


def _resolve_model_dtype(args, model):
    dtype_arg = str(getattr(args, "model_dtype", "float16")).lower()
    if dtype_arg == "auto":
        try:
            return next(model.parameters()).dtype
        except StopIteration:
            return torch.float16
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_arg not in dtype_map:
        raise ValueError(f"Unsupported model dtype: {dtype_arg}")
    return dtype_map[dtype_arg]


def _autocast_context(dtype):
    if dtype == torch.float32:
        return nullcontext
    return lambda: torch.cuda.amp.autocast(dtype=dtype)


def add_new_module(name, original_module, added_module):
    levels = name.split('.')
    if len(levels) > 1:
        mod_ = original_module
        for l_idx in range(len(levels)-1):
            if levels[l_idx].isdigit():
                mod_ = mod_[int(levels[l_idx])]
            else:
                mod_ = getattr(mod_, levels[l_idx])
        setattr(mod_, levels[-1], added_module)
    else:
        setattr(original_module, name, added_module)     


def _is_qwen_model(args):
    net = getattr(args, "net", "") or ""
    model = getattr(args, "model", "") or ""
    text = f"{net} {model}".lower()
    return "qwen" in text


def _layer_hidden(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _qwen_gqa_reduce_o_proj_act(act, qlayer):
    attn = qlayer.self_attn
    v_features = attn.v_proj.out_features
    o_features = attn.o_proj.in_features
    if act.numel() == v_features:
        return act
    if act.numel() != o_features:
        return act

    groups = getattr(attn, "num_key_value_groups", None)
    head_dim = getattr(attn, "head_dim", None)
    if groups is None or head_dim is None:
        return act
    if v_features * groups != o_features or v_features % head_dim != 0:
        return act

    kv_heads = v_features // head_dim
    return act.view(kv_heads, groups, head_dim).amax(dim=1).reshape(-1)


def _qwen_gqa_out_smooth_init(layer, qlayer, act_scales, layer_name_prefix, layer_idx, args, dev, dtype):
    attn = qlayer.self_attn
    if attn.v_proj.out_features == attn.o_proj.in_features:
        return None, None

    act_key = f"{layer_name_prefix}.{layer_idx}.self_attn.o_proj"
    if act_key not in act_scales:
        return None, None

    act = act_scales[act_key].to(device=dev, dtype=dtype).clamp(min=1e-5)
    act = _qwen_gqa_reduce_o_proj_act(act, qlayer)
    if act.numel() != attn.v_proj.out_features:
        return None, None

    weight = attn.v_proj.weight.abs().max(dim=1)[0].clamp(min=1e-5)
    scale = (act.pow(args.alpha) / weight.pow(1 - args.alpha)).clamp(min=1e-5)
    shift = torch.zeros_like(scale)
    return scale, shift


def _lensq_enabled(args):
    return bool(getattr(args, "lensq", False) and getattr(args, "lensq_lambda", 0.0) > 0)


def _load_lensq_lens(model, args, dev, logger):
    if not _lensq_enabled(args):
        return None

    lens_path = getattr(args, "lensq_tuned_lens_path", None)
    if lens_path is None:
        raise ValueError("--lensq requires --lensq_tuned_lens_path")

    lens_repo = getattr(args, "lensq_tuned_lens_repo", None)
    if lens_repo:
        lens_repo = os.path.abspath(lens_repo)
        if os.path.exists(lens_repo) and lens_repo not in sys.path:
            sys.path.insert(0, lens_repo)

    try:
        from tuned_lens.nn.lenses import TunedLens
    except Exception as exc:
        raise ImportError(
            "Failed to import tuned_lens. Set --lensq_tuned_lens_repo to the "
            "local tuned-lens repository or install tuned-lens in this environment."
        ) from exc

    lens = TunedLens.from_model_and_pretrained(model, lens_path, map_location=dev)
    lens = lens.to(dev)
    lens.eval()
    lens.requires_grad_(False)
    if logger is not None:
        logger.info(
            "Loaded frozen LensQ tuned lens from %s with lambda=%s, schedule=%s, lambda_min=%s, power=%s, positions=%s, loss=%s, topk=%s, token_weight=%s",
            lens_path,
            getattr(args, "lensq_lambda", 0.0),
            getattr(args, "lensq_lambda_schedule", "constant"),
            getattr(args, "lensq_lambda_min", 0.0),
            getattr(args, "lensq_lambda_power", 1.0),
            getattr(args, "lensq_positions", 0),
            getattr(args, "lensq_loss", "full_kl"),
            getattr(args, "lensq_topk", 10),
            getattr(args, "lensq_token_weight", "none"),
        )
    return lens


def _use_lensq_for_block(args, block_idx):
    start = getattr(args, "lensq_start_layer", 0)
    end = getattr(args, "lensq_end_layer", -1)
    if block_idx < start:
        return False
    if end >= 0 and block_idx > end:
        return False
    return True


def _lensq_lambda_for_block(args, block_idx, num_blocks, lens=None):
    if not _use_lensq_for_block(args, block_idx):
        return 0.0

    max_lambda = float(getattr(args, "lensq_lambda", 0.0))
    schedule = getattr(args, "lensq_lambda_schedule", "constant")
    if schedule == "constant":
        return max_lambda

    start = int(getattr(args, "lensq_start_layer", 0))
    end = int(getattr(args, "lensq_end_layer", -1))
    if end < 0:
        end = num_blocks - 1
        if lens is not None:
            end = min(end, len(lens) - 2)

    if block_idx > end:
        return 0.0
    if end <= start:
        progress = 1.0
    else:
        progress = (block_idx - start) / (end - start)
        progress = min(max(progress, 0.0), 1.0)

    power = float(getattr(args, "lensq_lambda_power", 1.0))
    min_lambda = float(getattr(args, "lensq_lambda_min", 0.0))
    return min_lambda + (max_lambda - min_lambda) * (progress ** power)


def _lensq_confidence_weights(teacher_logits, args):
    weight_mode = getattr(args, "lensq_token_weight", "none")
    if weight_mode == "none":
        return None
    if weight_mode != "confidence":
        raise ValueError(f"Unsupported LensQ token weighting: {weight_mode}")

    teacher_logp = teacher_logits.log_softmax(dim=-1)
    teacher_prob = teacher_logp.exp()
    entropy = -(teacher_prob * teacher_logp).sum(dim=-1)
    vocab_log = math.log(teacher_logits.shape[-1])
    confidence = (1.0 - entropy / vocab_log).clamp(
        min=float(getattr(args, "lensq_confidence_floor", 0.0)),
        max=1.0,
    )
    power = float(getattr(args, "lensq_confidence_power", 1.0))
    if power != 1.0:
        confidence = confidence.pow(power)
    return confidence.detach()


def _lensq_weighted_mean(per_position_loss, weights):
    if weights is None:
        return per_position_loss.mean()
    denom = weights.sum().clamp(min=1e-6)
    return (per_position_loss * weights).sum() / denom


def _lensq_kl_loss(lens, fp_out, quant_out, block_idx, args):
    lens_idx = block_idx + 1
    if lens is None or lens_idx >= len(lens):
        return None

    total_positions = quant_out.shape[0] * quant_out.shape[1]
    max_positions = int(getattr(args, "lensq_positions", 0))
    num_positions = min(max_positions, total_positions)
    if num_positions <= 0:
        return None

    fp_flat = fp_out.reshape(total_positions, fp_out.shape[-1])
    quant_flat = quant_out.reshape(total_positions, quant_out.shape[-1])

    if num_positions < total_positions:
        selected = torch.randperm(total_positions, device=quant_out.device)[:num_positions]
        fp_flat = fp_flat.index_select(0, selected)
        quant_flat = quant_flat.index_select(0, selected)

    loss_type = getattr(args, "lensq_loss", "full_kl")
    with torch.no_grad():
        teacher_logits = lens(fp_flat, idx=lens_idx).float()
        weights = _lensq_confidence_weights(teacher_logits, args)
    student_logits = lens(quant_flat, idx=lens_idx).float()

    if loss_type == "full_kl":
        teacher_logp = teacher_logits.log_softmax(dim=-1)
        student_logp = student_logits.log_softmax(dim=-1)
        per_position_loss = torch.sum(
            teacher_logp.exp() * (teacher_logp - student_logp),
            dim=-1,
        )
    elif loss_type in {"topk_kl", "topk_ce"}:
        topk = min(int(getattr(args, "lensq_topk", 10)), teacher_logits.shape[-1])
        _, teacher_topk_idx = teacher_logits.topk(topk, dim=-1)
        teacher_topk_logits = teacher_logits.gather(dim=-1, index=teacher_topk_idx)
        teacher_logp = teacher_topk_logits.log_softmax(dim=-1)
        if loss_type == "topk_kl":
            student_topk_logits = student_logits.gather(dim=-1, index=teacher_topk_idx)
            student_logp = student_topk_logits.log_softmax(dim=-1)
        else:
            student_logp = student_logits.log_softmax(dim=-1).gather(
                dim=-1,
                index=teacher_topk_idx,
            )
        per_position_loss = torch.sum(
            teacher_logp.exp() * (teacher_logp - student_logp),
            dim=-1,
        )
    else:
        raise ValueError(f"Unsupported LensQ loss: {loss_type}")

    return _lensq_weighted_mean(per_position_loss, weights)

def omniquant(
    lm,
    args,
    dataloader,
    act_scales,
    act_shifts,
    logger=None,
):
    logger.info("Starting ...")
    
    # move embedding layer and first layer to target device
    model = lm.model
    dev = lm.device
    use_cache = model.config.use_cache
    model.config.use_cache = False
    is_llama = False
    is_qwen = _is_qwen_model(args)
    if "llama" in args.net.lower():
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        DecoderLayer = QuantLlamaDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1"
        }
        layer_name_prefix = "model.layers"
    elif is_qwen:
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb = model.model.rotary_emb.to(dev)
        DecoderLayer = QuantQwen2DecoderLayer
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1"
        }
        layer_name_prefix = "model.layers"
    elif "opt" in args.net.lower():
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
        DecoderLayer = QuantOPTDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "out_proj":"out",
            "fc1":"fc1"
        }
        layer_name_prefix = "model.decoder.layers"
    elif "falcon" in args.net.lower():
        layers = model.transformer.h
        model.transformer.word_embeddings.to(dev)
        model.transformer.ln_f.to(dev)
        model.lm_head.to(dev)
        DecoderLayer = QuantFalconDecoderLayer
        layer_name_prefix = "model.transformer.h"
    elif 'mixtral' in args.net.lower():
        is_llama = True   # same to llama except ffn
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        layer_name_prefix = "model.layers"
    else:
        raise ValueError("Only support for opt/llama/Llama-2/falcon/mixtral/qwen now")
    
    lensq_lens = _load_lensq_lens(model, args, dev, logger)
    
    layers[0] = layers[0].to(dev)
    model_dtype = _resolve_model_dtype(args, model)
    if args.deactive_amp and args.epochs>0:
        dtype = torch.float
        traincast = nullcontext
    else:
        dtype = model_dtype
        traincast = _autocast_context(dtype)
    inps = torch.zeros(
        (args.nsamples, lm.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0}

    # catch the first layer input
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.is_llama = False
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            if self.is_llama:
                cache["position_ids"] = kwargs["position_ids"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    layers[0].is_llama = is_llama

    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    
    # move embedding layer and first layer to cpu
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    if "llama" in args.net.lower() or "mixtral" in args.net.lower() or is_qwen:
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif "opt" in args.net.lower():
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.cpu()
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    elif 'falcon' in args.model:
        model.transformer.word_embeddings =  model.transformer.word_embeddings.cpu()
    else:
        raise ValueError("Only support for opt/llama/Llama-2/falcon/mixtral/qwen now")
    torch.cuda.empty_cache()

    
    # same input of first layer for fp model and quant model
    quant_inps = inps
    fp_inps = copy.deepcopy(inps)   # take output of fp model as input
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None # take output of quantization model as input
    
    attention_mask = cache["attention_mask"]

    if attention_mask is not None:
        attention_mask_batch = attention_mask.repeat(args.batch_size,1,1,1) if args.deactive_amp else attention_mask.repeat(args.batch_size,1,1,1).float()
    else:
        logger.info(
            "No attention mask caught from the first layer."
            " Seems that model's attention works without a mask."
        )
        attention_mask_batch = None

    loss_func = torch.nn.MSELoss()
    if is_llama:
        position_ids = cache["position_ids"]
    else:
        position_ids = None



    if args.resume:
        omni_parameters = torch.load(args.resume)
    else:
        omni_parameters = {}

    
    
    for i in range(len(layers)):
        logger.info(f"=== Start quantize layer {i} ===")
        layer = layers[i].to(dev)
        if "mixtral" in args.net.lower():  
            # for mixtral, we only leverage lwc, which can be achieve by simply replace Linear with QuantLinear
            qlayer = copy.deepcopy(layer)
            for name, module in qlayer.named_modules():
                if isinstance(module,torch.nn.Linear) and not "gate" in name:       # do not quantize gate
                    quantlinear = QuantLinear(module, args.weight_quant_params, args.act_quant_params)
                    add_new_module(name, qlayer, quantlinear)    
        else:
            qlayer = DecoderLayer(lm.model.config, layer, args)
        qlayer = qlayer.to(dev)
        if args.deactive_amp and args.epochs > 0:
            qlayer.float()

        
        # obtain output of full-precision model
        set_quant_state(qlayer, weight_quant=False, act_quant=False)
        if args.epochs > 0:
            with torch.no_grad():
                with traincast():
                    for j in range(args.nsamples):
                        fp_inps[j] = _layer_hidden(
                            qlayer(
                                fp_inps[j].unsqueeze(0),
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                            )
                        )
                        if args.aug_loss:
                            fp_inps_2[j] = _layer_hidden(
                                qlayer(
                                    quant_inps[j].unsqueeze(0),
                                    attention_mask=attention_mask,
                                    position_ids=position_ids,
                                )
                            )
        # init smooth parameters
        set_quant_state(qlayer, weight_quant=False, act_quant=True)  # weight will be manually quantized before forward
        qlayer.let = args.let
        use_shift = True 
        if is_llama or args.abits == 16:
            use_shift = False                   # deactivate channel-wise shifting for llama model and weight-only quantization
        if args.let:
            # init channel-wise scaling and shift
            qkt_features = qlayer.self_attn.q_proj.out_features
            if is_qwen and qlayer.self_attn.q_proj.out_features != qlayer.self_attn.k_proj.out_features:
                qkt_features = qlayer.self_attn.k_proj.out_features
            qlayer.register_parameter("qkt_smooth_scale",torch.nn.Parameter(torch.ones(qkt_features,device=dev, dtype=dtype)))
            is_qwen_gqa = is_qwen and qlayer.self_attn.v_proj.out_features != qlayer.self_attn.o_proj.in_features
            for name,module in qlayer.named_modules():
                if isinstance(module, QuantLinear):
                    for key in pairs.keys():
                        if is_qwen_gqa and key == "o_proj":
                            continue
                        if key in name:
                            act = act_scales[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            weight = module.weight.abs().max(dim=0)[0].clamp(min=1e-5)
                            scale = (act.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            if use_shift and not is_llama:
                                shift = act_shifts[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype)
                            else:
                                shift = torch.zeros_like(scale)
                            qlayer.register_parameter(f"{pairs[key]}_smooth_shift",torch.nn.Parameter(shift))
                            qlayer.register_parameter(f"{pairs[key]}_smooth_scale",torch.nn.Parameter(scale))
            if is_qwen_gqa:
                scale, shift = _qwen_gqa_out_smooth_init(layer, qlayer, act_scales, layer_name_prefix, i, args, dev, dtype)
                if scale is not None:
                    qlayer.register_parameter("out_smooth_shift", torch.nn.Parameter(shift))
                    qlayer.register_parameter("out_smooth_scale", torch.nn.Parameter(scale))
                                
        if args.resume:
            qlayer.load_state_dict(omni_parameters[i], strict=False)
        

        if args.epochs > 0:
            with torch.no_grad():
                qlayer.float()      # required for AMP training
            # create optimizer
            optimizer = torch.optim.AdamW(
                [{"params":let_parameters(qlayer, use_shift),"lr":args.let_lr}, {"params":lwc_parameters(qlayer),"lr":args.lwc_lr}],weight_decay=args.wd)
            loss_scaler = utils.NativeScalerWithGradNormCount()
            
            for epochs in range(args.epochs):
                loss_list = []
                mse_loss_list = []
                lensq_loss_list = []
                norm_list = []
                for j in range(args.nsamples//args.batch_size):    
                    index = j * args.batch_size
                    # obtain output of quantization model
                    with traincast():
                        smooth_and_quant_temporary(qlayer, args, is_llama)
                        quant_out = _layer_hidden(
                            qlayer(
                                quant_inps[index:index+args.batch_size,],
                                attention_mask=attention_mask_batch,
                                position_ids=position_ids,
                            )
                        )
                        mse_loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                        loss = mse_loss
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
                        lensq_loss = None
                        lensq_weight = _lensq_lambda_for_block(args, i, len(layers), lensq_lens)
                        if lensq_lens is not None and lensq_weight > 0:
                            lensq_loss = _lensq_kl_loss(
                                lensq_lens,
                                fp_inps[index:index+args.batch_size,],
                                quant_out,
                                i,
                                args,
                            )
                            if lensq_loss is not None:
                                loss = loss + lensq_weight * lensq_loss
                    if not math.isfinite(loss.item()):
                        logger.info("Loss is NAN, stopping training")
                        pdb.set_trace()
                        
                    loss_list.append(loss.detach().cpu())
                    mse_loss_list.append(mse_loss.detach().cpu())
                    if lensq_loss is not None:
                        lensq_loss_list.append(lensq_loss.detach().cpu())
                    optimizer.zero_grad()
                    norm = loss_scaler(loss, optimizer,parameters= get_omni_parameters(qlayer, use_shift)).cpu()
                    norm_list.append(norm.data)

                loss_mean = torch.stack(loss_list).mean()
                mse_loss_mean = torch.stack(mse_loss_list).mean()
                norm_mean = torch.stack(norm_list).mean()
                lensq_msg = ""
                if lensq_loss_list:
                    lensq_loss_mean = torch.stack(lensq_loss_list).mean()
                    lensq_msg = (
                        f" mse_loss:{mse_loss_mean} lensq_kl:{lensq_loss_mean}"
                        f" lensq_lambda:{lensq_weight} lensq_loss:{getattr(args, 'lensq_loss', 'full_kl')}"
                        f" lensq_token_weight:{getattr(args, 'lensq_token_weight', 'none')}"
                    )
                logger.info(f"layer {i} iter {epochs} loss:{loss_mean}{lensq_msg} norm:{norm_mean} max memory_allocated {torch.cuda.max_memory_allocated(lm._device) / 1024**2} ")
            clear_temp_variable(qlayer)
            del optimizer
        if args.deactive_amp:
            qlayer.float()
        else:
            qlayer.to(dtype=dtype)
        # real smooth and quantization
        smooth_and_quant_inplace(qlayer, args, is_llama)
        if args.epochs>0:
            # update input of quantization model
            with torch.no_grad():
                # with torch.cuda.amp.autocast():
                with traincast():
                    for j in range(args.nsamples):
                        quant_inps[j] = _layer_hidden(
                            qlayer(
                                quant_inps[j].unsqueeze(0),
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                            )
                        )
            register_scales_and_zeros(qlayer)
            layers[i] = qlayer.to("cpu")
            omni_parameters[i] = omni_state_dict(qlayer)
            torch.save(omni_parameters, os.path.join(args.output_dir, f"omni_parameters.pth"))
        else:
            register_scales_and_zeros(qlayer)
            layers[i] = qlayer.to("cpu")
        if args.real_quant:
            assert args.wbits in [2,3,4] and args.abits >= 16   # only support weight-only quantization
            named_linears = get_named_linears(qlayer)
            for name, module in named_linears.items():
                scales = module.weight_quantizer.scales
                zeros = module.weight_quantizer.zeros
                group_size = module.weight_quantizer.group_size
                dim0 = module.weight.shape[0]
                scales = scales.view(dim0,-1)
                zeros = zeros.view(dim0,-1)
                if args.wbits == 3:
                    q_linear = qlinear_cuda.QuantLinear(args.wbits, group_size, module.in_features,module.out_features,not module.bias is None)
                else:
                    q_linear = qlinear_triton.QuantLinear(args.wbits, group_size, module.in_features,module.out_features,not module.bias is None)
                q_linear.pack(module.cpu(),  scales.float().cpu(), zeros.float().cpu())
                add_new_module(name, qlayer, q_linear)       
                print(f"pack quantized {name} finished")
                del module        
        del layer
        torch.cuda.empty_cache()

    del inps
    del quant_inps
    del fp_inps
    del fp_inps_2
    torch.cuda.empty_cache()
    gc.collect()                    
    model.config.use_cache = use_cache
    return model

