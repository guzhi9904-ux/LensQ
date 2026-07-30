from collections import OrderedDict
from quantize.int_linear import QuantLinear
import torch
from quantize.int_matmul import QuantMatMul
from models.transformation import *


def let_parameters(model, use_shift=True):
    params = []
    template = "smooth" if use_shift else "smooth_scale"
    for n, m in model.named_parameters():
        if n.find(template) > -1:
            params.append(m)
    return iter(params)  

def lwc_parameters(model):
    params = []
    for n, m in model.named_parameters():
        if n.find('bound_factor') > -1:
            params.append(m)
    return iter(params)  

def get_omni_parameters(model, use_shift=True):
    params = []
    template = "smooth" if use_shift else "smooth_scale"
    for n, m in model.named_parameters():
        if n.find('bound_factor') > -1 or n.find(template) > -1:
            params.append(m)
    return iter(params)  

def omni_state_dict(model, destination=None, prefix='', keep_vars=False):
    if destination is None:
        destination = OrderedDict()
    for name, param in model.named_parameters():
        if name.find('smooth') > -1 or name.find('bound_factor') > -1:
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination

def register_scales_and_zeros(model):
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            module.weight_quantizer.register_scales_and_zeros()

class TruncateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, threshold):
        truncated_tensor = input.clone()
        truncated_tensor[truncated_tensor.abs() < threshold] = truncated_tensor[truncated_tensor.abs() < threshold].sign() * threshold
        return truncated_tensor
        

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        return grad_input, None

     
def truncate_number(number, threshold=1e-2):
    # avoid overflow with AMP training
    return TruncateFunction.apply(number, threshold)     


def _smooth_fc_fc_supported(fc1, fc2, scales):
    scale_size = scales.numel()
    return (
        getattr(fc1, "out_features", None) == scale_size
        and getattr(fc2, "in_features", None) == scale_size
    )


def _smooth_q_k_supported(q_proj, k_proj, scales):
    scale_size = scales.numel()
    return (
        getattr(q_proj, "out_features", None) == scale_size
        and getattr(k_proj, "out_features", None) == scale_size
    )


def _repeat_kv_scales_for_gqa(attn, scales, target_features):
    if scales.numel() == target_features:
        return scales

    num_groups = getattr(attn, "num_key_value_groups", None)
    head_dim = getattr(attn, "head_dim", None)
    if num_groups is None or head_dim is None:
        return None
    if scales.numel() % head_dim != 0:
        return None
    num_kv_heads = scales.numel() // head_dim
    if num_kv_heads * num_groups * head_dim != target_features:
        return None
    return scales.view(num_kv_heads, head_dim).repeat_interleave(num_groups, dim=0).reshape(-1)


def smooth_q_k_temporary_auto(attn, scales):
    q_proj = attn.q_proj
    k_proj = attn.k_proj
    if _smooth_q_k_supported(q_proj, k_proj, scales):
        smooth_q_k_temporary(q_proj, k_proj, scales)
        return

    q_scales = _repeat_kv_scales_for_gqa(attn, scales, q_proj.out_features)
    if q_scales is None or k_proj.out_features != scales.numel():
        return

    q_proj.use_temporary_parameter = True
    k_proj.use_temporary_parameter = True
    q_proj.temp_weight = q_proj.temp_weight / q_scales.view(-1, 1)
    q_proj.temp_bias = q_proj.temp_bias / q_scales.view(-1)
    k_proj.temp_weight = k_proj.temp_weight * scales.view(-1, 1)
    k_proj.temp_bias = k_proj.temp_bias * scales.view(-1)


def smooth_q_k_inplace_auto(attn, scales):
    q_proj = attn.q_proj
    k_proj = attn.k_proj
    if _smooth_q_k_supported(q_proj, k_proj, scales):
        smooth_q_k_inplace(q_proj, k_proj, scales)
        return

    q_scales = _repeat_kv_scales_for_gqa(attn, scales, q_proj.out_features)
    if q_scales is None or k_proj.out_features != scales.numel():
        return

    q_proj.use_temporary_parameter = False
    k_proj.use_temporary_parameter = False
    q_proj.weight.div_(q_scales.view(-1, 1))
    q_proj.bias.div_(q_scales.view(-1))
    k_proj.weight.mul_(scales.view(-1, 1))
    k_proj.bias.mul_(scales.view(-1))


def smooth_v_o_temporary_auto(attn, scales, shifts=None):
    v_proj = attn.v_proj
    o_proj = attn.o_proj
    if _smooth_fc_fc_supported(v_proj, o_proj, scales):
        smooth_fc_fc_temporary(v_proj, o_proj, scales, shifts)
        return

    o_scales = _repeat_kv_scales_for_gqa(attn, scales, o_proj.in_features)
    if o_scales is None or v_proj.out_features != scales.numel():
        return

    if shifts is None:
        shifts = torch.zeros_like(scales)
    o_shifts = _repeat_kv_scales_for_gqa(attn, shifts, o_proj.in_features)
    if o_shifts is None:
        return

    v_proj.use_temporary_parameter = True
    o_proj.use_temporary_parameter = True
    if hasattr(v_proj, "temp_weight"):
        v_proj.temp_bias = (v_proj.temp_bias - shifts) / scales.view(-1)
        v_proj.temp_weight = v_proj.temp_weight / scales.view(-1, 1)
    else:
        v_proj.temp_bias = v_proj.bias / scales.view(-1)
        v_proj.temp_weight = v_proj.weight / scales.view(-1, 1)

    if hasattr(o_proj, "bias") and o_proj.bias is not None:
        o_proj.temp_bias = o_proj.bias + o_proj.weight @ o_shifts
    else:
        o_proj.temp_bias = o_proj.weight @ o_shifts
    o_proj.temp_weight = o_proj.weight * o_scales.view(1, -1)


def smooth_v_o_inplace_auto(attn, scales, shifts=None):
    v_proj = attn.v_proj
    o_proj = attn.o_proj
    if _smooth_fc_fc_supported(v_proj, o_proj, scales):
        smooth_fc_fc_inplace(v_proj, o_proj, scales, shifts)
        return

    o_scales = _repeat_kv_scales_for_gqa(attn, scales, o_proj.in_features)
    if o_scales is None or v_proj.out_features != scales.numel():
        return

    if shifts is None:
        shifts = torch.zeros_like(scales)
    o_shifts = _repeat_kv_scales_for_gqa(attn, shifts, o_proj.in_features)
    if o_shifts is None:
        return

    v_proj.use_temporary_parameter = False
    o_proj.use_temporary_parameter = False
    v_proj.bias.sub_(shifts)
    v_proj.bias.div_(scales.view(-1))
    v_proj.weight.div_(scales.view(-1, 1))
    if hasattr(o_proj, "bias") and o_proj.bias is not None:
        o_proj.bias.add_(o_proj.weight @ o_shifts)
    else:
        del o_proj.bias
        o_proj.register_buffer("bias", o_proj.weight @ o_shifts)
    o_proj.weight.mul_(o_scales.view(1, -1))


def smooth_and_quant_temporary(model, args, isllama):
    clear_temp_variable(model)
    if args.let:
        with torch.no_grad():
            for name, module in model.named_parameters():
                if "smooth_scale" in name:
                    module.data = truncate_number(module)
        if isllama:
            smooth_ln_fcs_temporary(model.input_layernorm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj],
                                    model.qkv_smooth_scale,model.qkv_smooth_shift)
            smooth_ln_fcs_temporary(model.post_attention_layernorm,[model.mlp.up_proj,model.mlp.gate_proj],
                                    model.fc1_smooth_scale,model.fc1_smooth_shift)
            if hasattr(model, "out_smooth_scale"):
                smooth_v_o_temporary_auto(model.self_attn, model.out_smooth_scale, model.out_smooth_shift)
            if hasattr(model, "qkt_smooth_scale"):
                smooth_q_k_temporary_auto(model.self_attn, model.qkt_smooth_scale)
            model.mlp.down_proj.temp_weight = model.mlp.down_proj.weight
        else:
            smooth_ln_fcs_temporary(model.self_attn_layer_norm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj],
                                    model.qkv_smooth_scale,model.qkv_smooth_shift)
            smooth_ln_fcs_temporary(model.final_layer_norm,[model.fc1],
                                    model.fc1_smooth_scale,model.fc1_smooth_shift)
            smooth_ln_fcs_temporary(model.self_attn.v_proj,model.self_attn.out_proj,
                                model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_temporary(model.self_attn.q_proj, model.self_attn.k_proj,
                                model.qkt_smooth_scale)
            model.fc2.temp_weight = model.fc2.weight
    else:
        for name, module in model.named_modules():
            if isinstance(module, QuantLinear):
                module.temp_weight = module.weight
    # quant
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            if hasattr(module, "temp_weight"):
                module.temp_weight = module.weight_quantizer(module.temp_weight)
            else:
                module.temp_weight = module.weight_quantizer(module.weight)
            if not hasattr(module, "temp_bias"):
                module.temp_bias = module.bias
            module.use_temporary_parameter=True
            
def clear_temp_variable(model):
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            if hasattr(module, "temp_weight"):
                del module.temp_weight
            if hasattr(module, "temp_bias"):
                del module.temp_bias

@torch.no_grad()   
def smooth_and_quant_inplace(model, args, isllama):
    if args.let:
        for name, module in model.named_parameters():
            if "smooth_scale" in name:
                module.data = truncate_number(module)
        if isllama:
            smooth_ln_fcs_inplace(model.input_layernorm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj],
                                    model.qkv_smooth_scale,model.qkv_smooth_shift)
            smooth_ln_fcs_inplace(model.post_attention_layernorm,[model.mlp.up_proj,model.mlp.gate_proj],
                                    model.fc1_smooth_scale,model.fc1_smooth_shift)
            if hasattr(model, "out_smooth_scale"):
                smooth_v_o_inplace_auto(model.self_attn, model.out_smooth_scale, model.out_smooth_shift)
        else: # opt
            smooth_ln_fcs_inplace(model.self_attn_layer_norm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj],
                                    model.qkv_smooth_scale,model.qkv_smooth_shift)
            smooth_ln_fcs_inplace(model.final_layer_norm,[model.fc1],
                                    model.fc1_smooth_scale,model.fc1_smooth_shift)
            smooth_fc_fc_inplace(model.self_attn.v_proj,model.self_attn.out_proj,
                                model.out_smooth_scale, model.out_smooth_shift)
        if hasattr(model, "qkt_smooth_scale"):
            smooth_q_k_inplace_auto(model.self_attn, model.qkt_smooth_scale)
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            module.weight = module.weight_quantizer(module.weight)
            module.use_temporary_parameter=False

def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
    # setting weight quantization here does not affect actual forward pass
    self.use_weight_quant = weight_quant
    self.use_act_quant = act_quant
    for m in self.modules():
        if isinstance(m, (QuantLinear, QuantMatMul)):
            m.set_quant_state(weight_quant, act_quant)
