"""Layer-wise predictive drift diagnostics for OmniQuant models.

This script compares a full-precision model against one quantized target
configuration on the same diagnostic samples. It reports hidden-state MSE plus
logit-lens and optional tuned-lens distribution drift.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datautils import get_loaders  # noqa: E402
from models.LMClass import LMClass  # noqa: E402
from quantize.omniquant import omniquant  # noqa: E402


LOGGER = logging.getLogger("lens_diagnostic")


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update_sum(self, value: torch.Tensor | float, count: int) -> None:
        if isinstance(value, torch.Tensor):
            value = float(value.detach().cpu().item())
        self.total += float(value)
        self.count += int(count)

    def update_values(self, values: torch.Tensor) -> None:
        values = values.detach().float()
        self.update_sum(values.sum(), values.numel())

    @property
    def avg(self) -> float | None:
        if self.count == 0:
            return None
        return self.total / self.count


class HFLogitLens(nn.Module):
    """Small fallback logit lens for common decoder-only HF models."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.final_norm = self._get_final_norm(model)
        self.unembedding = model.get_output_embeddings()
        self.requires_grad_(False)

    @staticmethod
    def _get_final_norm(model: nn.Module) -> nn.Module:
        base = getattr(model, "base_model", None)
        model_type = getattr(getattr(model, "config", None), "model_type", "")

        if model_type == "opt" and base is not None:
            norm = getattr(base.decoder, "final_layer_norm", None)
            return norm if norm is not None else nn.Identity()

        if base is not None and hasattr(base, "norm"):
            return base.norm

        if base is not None and hasattr(base, "ln_f"):
            return base.ln_f

        raise NotImplementedError(
            "Could not infer final norm for logit lens. Pass --tuned_lens_repo "
            "or add this model type to HFLogitLens._get_final_norm."
        )

    def forward(self, h: torch.Tensor, idx: int) -> torch.Tensor:
        del idx
        return self.unembedding(self.final_norm(h))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FP hidden/lens predictions against RTN or OmniQuant."
    )
    parser.add_argument("--model", required=True, help="HF model name or local path.")
    parser.add_argument("--net", default=None, help="OmniQuant net name, e.g. opt-1.3b.")
    parser.add_argument(
        "--target",
        choices=["rtn", "omni"],
        required=True,
        help="Quantized target to compare against FP.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to saved omni_parameters.pth. Required for --target omni.",
    )
    parser.add_argument("--output_dir", required=True, help="Directory for JSON/CSV outputs.")
    parser.add_argument("--cache_dir", default="./cache", help="Dataset cache directory.")

    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--lwc", action="store_true", help="Enable LWC when loading Omni params.")
    parser.add_argument("--let", action="store_true", help="Enable LET when loading Omni params.")
    parser.add_argument("--act-scales", default=None)
    parser.add_argument("--act-shifts", default=None)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--disable_zero_point", action="store_true")
    parser.add_argument("--a_dynamic_method", default="per_token", choices=["per_token"])
    parser.add_argument("--w_dynamic_method", default="per_channel", choices=["per_channel"])
    parser.add_argument("--alpha", type=float, default=0.5)

    parser.add_argument("--calib_dataset", default="wikitext2")
    parser.add_argument("--calib_nsamples", type=int, default=128)
    parser.add_argument("--calib_seqlen", type=int, default=2048)
    parser.add_argument("--calib_batch_size", type=int, default=1)

    parser.add_argument("--diag_dataset", default="wikitext2")
    parser.add_argument("--diag_split", choices=["train", "test"], default="test")
    parser.add_argument("--diag_samples", type=int, default=4)
    parser.add_argument("--diag_seqlen", type=int, default=512)
    parser.add_argument("--diag_seed", type=int, default=1234)
    parser.add_argument(
        "--max_positions",
        type=int,
        default=128,
        help="Token positions sampled per diagnostic batch for vocab-space metrics.",
    )
    parser.add_argument("--topk", type=int, default=10)

    parser.add_argument(
        "--tuned_lens_repo",
        default=str((ROOT.parent / "tuned-lens").resolve()),
        help="Path to the local tuned-lens repository.",
    )
    parser.add_argument(
        "--tuned_lens_path",
        default=None,
        help="Optional trained tuned-lens directory with config.json and params.pt.",
    )
    parser.add_argument("--skip_logit_lens", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write layer_metrics.png if matplotlib is installed.")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda', or cuda device.")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--model_dtype",
        default="float16",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="dtype used when loading the HF model; use bfloat16 for Qwen-family models",
    )
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
    )
    parser.add_argument(
        "--save_trajectories",
        action="store_true",
        help="Write per-token lens trajectories and first-divergence statistics.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help=(
            "Run FP and quantized target passes sequentially. This avoids keeping "
            "two large models on GPU at once, at the cost of CPU RAM for FP references."
        ),
    )
    parser.add_argument(
        "--trajectory_lens",
        default="tuned",
        choices=["tuned", "logit"],
        help="Lens used for trajectory records. Use tuned with --tuned_lens_path.",
    )
    parser.add_argument(
        "--trajectory_max_records",
        type=int,
        default=128,
        help="Maximum full per-token trajectories to save to JSONL.",
    )
    parser.add_argument(
        "--trajectory_topk",
        type=int,
        default=None,
        help="Top-k token list saved per layer. Defaults to --topk.",
    )
    parser.add_argument(
        "--trajectory_kl_threshold",
        type=float,
        default=0.5,
        help="KL threshold used to mark first distribution divergence.",
    )
    parser.add_argument(
        "--trajectory_context_tokens",
        type=int,
        default=24,
        help="Number of context tokens to keep before each diagnosed position.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_net(model: str) -> str:
    name = Path(model).name
    return name or model.rstrip("/\\").split("/")[-1]


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_lm(cli: argparse.Namespace) -> LMClass:
    lm_args = SimpleNamespace(
        model=cli.model,
        batch_size=1,
        model_dtype=cli.model_dtype,
        attn_implementation=cli.attn_implementation,
    )
    lm = LMClass(lm_args)
    lm.model.eval()
    lm.model.requires_grad_(False)
    return lm


def build_quant_args(cli: argparse.Namespace, target: str) -> SimpleNamespace:
    net = cli.net or infer_net(cli.model)
    model_family = net.split("-")[0]
    resume = cli.resume if target == "omni" else None

    if target == "omni" and resume is None:
        raise ValueError("--resume is required when --target omni")

    args = SimpleNamespace(
        model=cli.model,
        cache_dir=cli.cache_dir,
        output_dir=str(Path(cli.output_dir) / f"{target}_quant_tmp"),
        save_dir=None,
        resume=resume,
        real_quant=False,
        calib_dataset=cli.calib_dataset,
        nsamples=cli.calib_nsamples,
        calib_seqlen=cli.calib_seqlen,
        batch_size=cli.calib_batch_size,
        seed=cli.seed,
        tasks="",
        eval_ppl=False,
        ppl_datasets="",
        num_fewshot=0,
        wbits=cli.wbits,
        abits=cli.abits,
        group_size=cli.group_size,
        alpha=cli.alpha,
        let_lr=5e-3,
        lwc_lr=1e-2,
        wd=0,
        epochs=0,
        let=cli.let if target == "omni" else False,
        lwc=cli.lwc if target == "omni" else False,
        aug_loss=False,
        symmetric=cli.symmetric,
        disable_zero_point=cli.disable_zero_point,
        a_dynamic_method=cli.a_dynamic_method,
        w_dynamic_method=cli.w_dynamic_method,
        limit=-1,
        multigpu=False,
        deactive_amp=False,
        model_dtype=cli.model_dtype,
        attn_implementation=cli.attn_implementation,
        net=net,
        act_scales=cli.act_scales or f"./act_scales/{net}.pt",
        act_shifts=cli.act_shifts or f"./act_shifts/{net}.pt",
        model_family=model_family,
    )

    if (args.wbits < 16 and args.wbits >= 8) or (args.abits < 16 and args.abits >= 8):
        args.deactive_amp = True

    args.weight_quant_params = {
        "n_bits": args.wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method,
        "group_size": args.group_size,
        "lwc": args.lwc,
        "disable_zero_point": args.disable_zero_point,
    }
    args.act_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.q_quant_params = dict(args.act_quant_params)
    args.k_quant_params = dict(args.act_quant_params)
    args.v_quant_params = dict(args.act_quant_params)
    args.p_quant_params = {
        "n_bits": 16,
        "metric": "fix0to1",
    }
    return args


def load_calibration_data(args: SimpleNamespace) -> list[tuple[torch.Tensor, torch.Tensor]]:
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_dir) / (
        f"dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}.cache"
    )
    if cache_path.exists():
        LOGGER.info("Loading calibration samples from %s", cache_path)
        dataloader = torch.load(cache_path, weights_only=False)
        cached_seqlen = int(dataloader[0][0].shape[-1]) if dataloader else None
        if cached_seqlen is not None and cached_seqlen != args.calib_seqlen:
            LOGGER.warning(
                "Cached calibration seqlen is %s, but --calib_seqlen is %s. "
                "Using the cached samples to match OmniQuant's original cache behavior.",
                cached_seqlen,
                args.calib_seqlen,
            )
        return dataloader

    LOGGER.info("Building calibration samples for %s", args.calib_dataset)
    dataloader, _ = get_loaders(
        args.calib_dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        model=args.model,
        seqlen=args.calib_seqlen,
    )
    torch.save(dataloader, cache_path)
    return dataloader


def load_optional_let_stats(args: SimpleNamespace) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
    if not args.let:
        return None, None

    act_scales = Path(args.act_scales)
    act_shifts = Path(args.act_shifts)
    if not act_scales.exists() or not act_shifts.exists():
        raise FileNotFoundError(
            "LET requested, but act scale/shift files were not found: "
            f"{act_scales}, {act_shifts}"
        )
    return torch.load(act_scales, weights_only=False), torch.load(act_shifts, weights_only=False)


def quantize_target_lm(lm: LMClass, cli: argparse.Namespace, device: torch.device) -> SimpleNamespace:
    quant_args = build_quant_args(cli, cli.target)
    Path(quant_args.output_dir).mkdir(parents=True, exist_ok=True)
    lm._device = device
    lm.seqlen = quant_args.calib_seqlen
    dataloader = load_calibration_data(quant_args)
    act_scales, act_shifts = load_optional_let_stats(quant_args)
    omniquant(lm, quant_args, dataloader, act_scales, act_shifts, LOGGER)
    lm.model.to(device)
    lm.model.eval()
    lm.model.requires_grad_(False)
    lm.model.config.use_cache = False
    return quant_args


def build_diagnostic_batches(cli: argparse.Namespace) -> list[torch.Tensor]:
    if cli.diag_seqlen < 2:
        raise ValueError("--diag_seqlen must be >= 2")
    if cli.diag_split == "train":
        dataloader, _ = get_loaders(
            cli.diag_dataset,
            nsamples=cli.diag_samples,
            seed=cli.diag_seed,
            model=cli.model,
            seqlen=cli.diag_seqlen,
        )
        return [inp for inp, _ in dataloader[: cli.diag_samples]]

    _, testenc = get_loaders(
        cli.diag_dataset,
        nsamples=max(cli.diag_samples, 1),
        seed=cli.diag_seed,
        model=cli.model,
        seqlen=cli.diag_seqlen,
    )
    input_ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
    chunks = input_ids.numel() // cli.diag_seqlen
    if chunks == 0:
        raise ValueError("Diagnostic split is shorter than --diag_seqlen")
    limit = min(cli.diag_samples, chunks)
    return [
        input_ids[:, i * cli.diag_seqlen : (i + 1) * cli.diag_seqlen]
        for i in range(limit)
    ]


def import_tuned_lens(repo_path: str):
    repo = Path(repo_path)
    if repo.exists() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from tuned_lens.nn.lenses import LogitLens, TunedLens
    except Exception as exc:  # pragma: no cover - depends on optional local repo
        LOGGER.warning("Could not import tuned-lens package: %s", exc)
        return None, None
    return LogitLens, TunedLens


def build_lenses(cli: argparse.Namespace, fp_model: nn.Module, device: torch.device) -> dict[str, nn.Module]:
    lenses: dict[str, nn.Module] = {}
    LogitLens, TunedLens = import_tuned_lens(cli.tuned_lens_repo)

    if not cli.skip_logit_lens:
        if LogitLens is not None:
            lenses["logit"] = LogitLens.from_model(fp_model)
        else:
            lenses["logit"] = HFLogitLens(fp_model)

    if cli.tuned_lens_path:
        if TunedLens is None:
            raise RuntimeError("A tuned lens path was provided, but tuned-lens could not be imported.")
        lenses["tuned"] = TunedLens.from_model_and_pretrained(
            fp_model,
            cli.tuned_lens_path,
            map_location=device,
        )

    if not lenses:
        raise ValueError("No lenses selected. Remove --skip_logit_lens or pass --tuned_lens_path.")

    for lens in lenses.values():
        lens.to(device)
        lens.eval()
        lens.requires_grad_(False)
    return lenses


def sample_positions(input_ids: torch.Tensor, max_positions: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seqlen = input_ids.shape
    valid_positions = seqlen - 1
    total = batch * valid_positions
    count = min(max_positions, total)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    flat = torch.randperm(total, generator=generator)[:count]
    batch_idx = flat // valid_positions
    pos_idx = flat % valid_positions
    return batch_idx.to(input_ids.device), pos_idx.to(input_ids.device)


def kl_from_logp(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    return torch.sum(logp.exp() * (logp - logq), dim=-1)


def entropy_from_logp(logp: torch.Tensor) -> torch.Tensor:
    return torch.sum(-logp.exp() * logp, dim=-1)


def topk_overlap(logp: torch.Tensor, logq: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return logp.new_empty(0)
    k = min(k, logp.shape[-1])
    p_idx = logp.topk(k, dim=-1).indices
    q_idx = logq.topk(k, dim=-1).indices
    overlap = (p_idx.unsqueeze(-1) == q_idx.unsqueeze(-2)).any(dim=-1)
    return overlap.float().sum(dim=-1) / float(k)


def sanitize_text(text: str) -> str:
    return text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def decode_token_id(tokenizer: Any, token_id: int) -> str:
    try:
        return sanitize_text(
            tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
        )
    except Exception:
        return str(int(token_id))


def decode_token_ids(tokenizer: Any, token_ids: torch.Tensor | list[int]) -> str:
    if isinstance(token_ids, torch.Tensor):
        token_ids = [int(x) for x in token_ids.detach().cpu().tolist()]
    try:
        return sanitize_text(
            tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
        )
    except Exception:
        return " ".join(str(int(x)) for x in token_ids)


def top_token_entries(logp_row: torch.Tensor, tokenizer: Any, k: int) -> list[dict[str, Any]]:
    if k <= 0:
        return []
    k = min(k, logp_row.shape[-1])
    values, indices = logp_row.topk(k, dim=-1)
    return [
        {
            "id": int(token_id.detach().cpu().item()),
            "token": decode_token_id(tokenizer, int(token_id.detach().cpu().item())),
            "prob": float(log_prob.exp().detach().cpu().item()),
        }
        for log_prob, token_id in zip(values, indices)
    ]


def maybe_int(value: int | None) -> int | None:
    return None if value is None else int(value)


def update_distribution_metrics(
    meters: dict[str, AverageMeter],
    prefix: str,
    fp_logp: torch.Tensor,
    target_logp: torch.Tensor,
    labels: torch.Tensor,
    topk: int,
) -> None:
    meters[f"{prefix}_kl_fp_to_target"].update_values(kl_from_logp(fp_logp, target_logp))
    meters[f"{prefix}_ce_fp"].update_values(F.nll_loss(fp_logp, labels, reduction="none"))
    meters[f"{prefix}_ce_target"].update_values(F.nll_loss(target_logp, labels, reduction="none"))
    meters[f"{prefix}_entropy_fp"].update_values(entropy_from_logp(fp_logp))
    meters[f"{prefix}_entropy_target"].update_values(entropy_from_logp(target_logp))
    meters[f"{prefix}_top{topk}_overlap"].update_values(topk_overlap(fp_logp, target_logp, topk))


@torch.no_grad()
def collect_metrics(
    fp_model: nn.Module,
    target_model: nn.Module,
    lenses: dict[str, nn.Module],
    tokenizer: Any,
    batches: list[torch.Tensor],
    cli: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    num_layers = int(fp_model.config.num_hidden_layers)
    layer_meters: list[dict[str, AverageMeter]] = [
        defaultdict(AverageMeter) for _ in range(num_layers)
    ]
    final_meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
    trajectory_payload: dict[str, Any] | None = None
    trajectory_layer_meters: list[dict[str, AverageMeter]] | None = None
    if cli.save_trajectories:
        if cli.trajectory_lens not in lenses:
            raise ValueError(
                f"--trajectory_lens {cli.trajectory_lens!r} is not available. "
                "Pass --tuned_lens_path or use --trajectory_lens logit."
            )
        if cli.trajectory_max_records < 0:
            raise ValueError("--trajectory_max_records must be non-negative")
        trajectory_topk = cli.trajectory_topk if cli.trajectory_topk is not None else cli.topk
        if trajectory_topk <= 0:
            raise ValueError("--trajectory_topk must be positive")
        trajectory_layer_meters = [
            defaultdict(AverageMeter) for _ in range(num_layers)
        ]
        trajectory_payload = {
            "lens": cli.trajectory_lens,
            "topk": int(trajectory_topk),
            "kl_threshold": float(cli.trajectory_kl_threshold),
            "records": [],
            "first_rows": [],
            "layer_stats": [],
        }

    fp_model.eval()
    target_model.eval()

    for batch_idx, batch in enumerate(tqdm(batches, desc=f"diagnostic {cli.target}")):
        input_ids = batch.to(device)
        b_idx, pos_idx = sample_positions(
            input_ids,
            max_positions=cli.max_positions,
            seed=cli.diag_seed + batch_idx,
        )
        labels = input_ids[b_idx, pos_idx + 1]

        fp_out = fp_model(input_ids, output_hidden_states=True, use_cache=False)
        target_out = target_model(input_ids, output_hidden_states=True, use_cache=False)

        fp_hidden = fp_out.hidden_states
        target_hidden = target_out.hidden_states
        if len(fp_hidden) != len(target_hidden):
            raise RuntimeError(
                f"Hidden-state count mismatch: FP={len(fp_hidden)} target={len(target_hidden)}"
            )

        final_sqerr = (fp_hidden[-1].float() - target_hidden[-1].float()).pow(2)
        final_meters["final_hidden_mse"].update_sum(final_sqerr.sum(), final_sqerr.numel())

        fp_final_logp = fp_out.logits[b_idx, pos_idx].float().log_softmax(dim=-1)
        target_final_logp = target_out.logits[b_idx, pos_idx].float().log_softmax(dim=-1)
        final_ce_fp_values = F.nll_loss(fp_final_logp, labels, reduction="none").detach().cpu()
        final_ce_target_values = F.nll_loss(target_final_logp, labels, reduction="none").detach().cpu()
        update_distribution_metrics(
            final_meters,
            "final",
            fp_final_logp,
            target_final_logp,
            labels,
            cli.topk,
        )

        num_positions = int(labels.numel())
        first_top1_divergence: list[int | None] = [None] * num_positions
        first_topk_drop: list[int | None] = [None] * num_positions
        first_kl_threshold: list[int | None] = [None] * num_positions
        top1_agree_counts = [0] * num_positions
        topk_keep_counts = [0] * num_positions
        kl_sums = [0.0] * num_positions
        kl_maxes = [0.0] * num_positions
        saved_local_indices: list[int] = []
        saved_trajectories: dict[int, list[dict[str, Any]]] = {}
        if trajectory_payload is not None:
            remaining = int(cli.trajectory_max_records) - len(trajectory_payload["records"])
            saved_local_indices = list(range(max(0, min(remaining, num_positions))))
            saved_trajectories = {idx: [] for idx in saved_local_indices}

        for layer in range(num_layers):
            fp_h_full = fp_hidden[layer].float()
            target_h_full = target_hidden[layer].float()
            sqerr = (fp_h_full - target_h_full).pow(2)
            layer_meters[layer]["hidden_mse"].update_sum(sqerr.sum(), sqerr.numel())

            fp_h = fp_hidden[layer][b_idx, pos_idx]
            target_h = target_hidden[layer][b_idx, pos_idx]

            for lens_name, lens in lenses.items():
                fp_logp = lens(fp_h, idx=layer).float().log_softmax(dim=-1)
                target_logp = lens(target_h, idx=layer).float().log_softmax(dim=-1)
                update_distribution_metrics(
                    layer_meters[layer],
                    lens_name,
                    fp_logp,
                    target_logp,
                    labels,
                    cli.topk,
                )

                if trajectory_payload is not None and lens_name == trajectory_payload["lens"]:
                    trajectory_topk = int(trajectory_payload["topk"])
                    layer_kl = kl_from_logp(fp_logp, target_logp)
                    fp_top1 = fp_logp.argmax(dim=-1)
                    target_top1 = target_logp.argmax(dim=-1)
                    top1_agree = fp_top1 == target_top1
                    target_topk = target_logp.topk(
                        min(trajectory_topk, target_logp.shape[-1]), dim=-1
                    ).indices
                    fp_top1_in_target_topk = (
                        target_topk == fp_top1.unsqueeze(-1)
                    ).any(dim=-1)
                    fp_top1_target_score = target_logp.gather(
                        -1, fp_top1.unsqueeze(-1)
                    ).squeeze(-1)
                    fp_top1_rank_in_target = (
                        target_logp > fp_top1_target_score.unsqueeze(-1)
                    ).sum(dim=-1) + 1

                    assert trajectory_layer_meters is not None
                    trajectory_layer_meters[layer]["top1_agreement"].update_values(
                        top1_agree.float()
                    )
                    trajectory_layer_meters[layer][
                        f"fp_top1_in_target_top{trajectory_topk}"
                    ].update_values(fp_top1_in_target_topk.float())
                    trajectory_layer_meters[layer]["fp_top1_rank_in_target"].update_values(
                        fp_top1_rank_in_target.float()
                    )
                    trajectory_layer_meters[layer]["kl_fp_to_target"].update_values(
                        layer_kl
                    )

                    layer_kl_cpu = layer_kl.detach().cpu()
                    top1_agree_cpu = top1_agree.detach().cpu()
                    topk_keep_cpu = fp_top1_in_target_topk.detach().cpu()
                    rank_cpu = fp_top1_rank_in_target.detach().cpu()
                    for local_idx in range(num_positions):
                        kl_value = float(layer_kl_cpu[local_idx].item())
                        kl_sums[local_idx] += kl_value
                        kl_maxes[local_idx] = max(kl_maxes[local_idx], kl_value)
                        if bool(top1_agree_cpu[local_idx].item()):
                            top1_agree_counts[local_idx] += 1
                        elif first_top1_divergence[local_idx] is None:
                            first_top1_divergence[local_idx] = layer

                        if bool(topk_keep_cpu[local_idx].item()):
                            topk_keep_counts[local_idx] += 1
                        elif first_topk_drop[local_idx] is None:
                            first_topk_drop[local_idx] = layer

                        if (
                            first_kl_threshold[local_idx] is None
                            and kl_value >= float(trajectory_payload["kl_threshold"])
                        ):
                            first_kl_threshold[local_idx] = layer

                    for local_idx in saved_local_indices:
                        fp_top1_id = int(fp_top1[local_idx].detach().cpu().item())
                        target_top1_id = int(target_top1[local_idx].detach().cpu().item())
                        target_rank = int(rank_cpu[local_idx].item())
                        fp_topk_entries = top_token_entries(
                            fp_logp[local_idx], tokenizer, trajectory_topk
                        )
                        target_topk_entries = top_token_entries(
                            target_logp[local_idx], tokenizer, trajectory_topk
                        )
                        fp_topk_ids = {entry["id"] for entry in fp_topk_entries}
                        target_topk_ids = {entry["id"] for entry in target_topk_entries}
                        saved_trajectories[local_idx].append(
                            {
                                "layer": layer,
                                "kl_fp_to_target": float(layer_kl_cpu[local_idx].item()),
                                "top1_agree": bool(top1_agree_cpu[local_idx].item()),
                                f"fp_top1_in_target_top{trajectory_topk}": bool(
                                    topk_keep_cpu[local_idx].item()
                                ),
                                f"top{trajectory_topk}_overlap": (
                                    len(fp_topk_ids & target_topk_ids)
                                    / float(min(trajectory_topk, fp_logp.shape[-1]))
                                ),
                                "fp_top1_rank_in_target": target_rank,
                                "fp_top1_id": fp_top1_id,
                                "fp_top1_token": decode_token_id(tokenizer, fp_top1_id),
                                "fp_top1_prob": float(
                                    fp_logp[local_idx, fp_top1_id]
                                    .exp()
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "target_top1_id": target_top1_id,
                                "target_top1_token": decode_token_id(
                                    tokenizer, target_top1_id
                                ),
                                "target_top1_prob": float(
                                    target_logp[local_idx, target_top1_id]
                                    .exp()
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "fp_topk": fp_topk_entries,
                                "target_topk": target_topk_entries,
                            }
                        )

        if trajectory_payload is not None:
            labels_cpu = labels.detach().cpu()
            b_idx_cpu = b_idx.detach().cpu()
            pos_idx_cpu = pos_idx.detach().cpu()
            for local_idx in range(num_positions):
                sample_row = int(b_idx_cpu[local_idx].item())
                position = int(pos_idx_cpu[local_idx].item())
                label_id = int(labels_cpu[local_idx].item())
                final_ce_fp = float(final_ce_fp_values[local_idx].item())
                final_ce_target = float(final_ce_target_values[local_idx].item())
                first_row = {
                    "sample_id": batch_idx,
                    "batch_row": sample_row,
                    "position": position,
                    "label_id": label_id,
                    "label_token": decode_token_id(tokenizer, label_id),
                    "final_ce_fp": final_ce_fp,
                    "final_ce_target": final_ce_target,
                    "final_ce_delta": final_ce_target - final_ce_fp,
                    "first_top1_divergence_layer": maybe_int(
                        first_top1_divergence[local_idx]
                    ),
                    f"first_fp_top1_drop_from_target_top{trajectory_payload['topk']}_layer": maybe_int(
                        first_topk_drop[local_idx]
                    ),
                    "first_kl_threshold_layer": maybe_int(
                        first_kl_threshold[local_idx]
                    ),
                    "top1_agreement_rate": top1_agree_counts[local_idx]
                    / float(num_layers),
                    f"fp_top1_in_target_top{trajectory_payload['topk']}_rate": topk_keep_counts[
                        local_idx
                    ]
                    / float(num_layers),
                    "mean_kl_fp_to_target": kl_sums[local_idx] / float(num_layers),
                    "max_kl_fp_to_target": kl_maxes[local_idx],
                }
                trajectory_payload["first_rows"].append(first_row)

                if local_idx in saved_trajectories:
                    current_id = int(input_ids[sample_row, position].detach().cpu().item())
                    context_start = max(
                        0, position - int(cli.trajectory_context_tokens) + 1
                    )
                    record = dict(first_row)
                    record.update(
                        {
                            "input_token_id": current_id,
                            "input_token": decode_token_id(tokenizer, current_id),
                            "context_tail": decode_token_ids(
                                tokenizer,
                                input_ids[sample_row, context_start : position + 1],
                            ),
                            "trajectory": saved_trajectories[local_idx],
                        }
                    )
                    trajectory_payload["records"].append(record)

        del fp_out, target_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    layer_rows = []
    for layer, meters in enumerate(layer_meters):
        row: dict[str, Any] = {"layer": layer}
        row.update({name: meter.avg for name, meter in sorted(meters.items())})
        layer_rows.append(row)

    final_row = {name: meter.avg for name, meter in sorted(final_meters.items())}
    if trajectory_payload is not None:
        assert trajectory_layer_meters is not None
        for layer, meters in enumerate(trajectory_layer_meters):
            row: dict[str, Any] = {"layer": layer}
            row.update({name: meter.avg for name, meter in sorted(meters.items())})
            trajectory_payload["layer_stats"].append(row)
        trajectory_payload["summary"] = build_trajectory_summary(
            trajectory_payload,
            num_layers=num_layers,
        )
    return layer_rows, final_row, trajectory_payload


@torch.no_grad()
def collect_fp_references(
    fp_model: nn.Module,
    batches: list[torch.Tensor],
    cli: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Collect FP references on CPU so the FP model can be released."""
    fp_model.eval()
    refs: list[dict[str, Any]] = []
    num_layers = int(fp_model.config.num_hidden_layers)

    for batch_idx, batch in enumerate(tqdm(batches, desc="diagnostic fp reference")):
        input_ids = batch.to(device)
        b_idx, pos_idx = sample_positions(
            input_ids,
            max_positions=cli.max_positions,
            seed=cli.diag_seed + batch_idx,
        )
        labels = input_ids[b_idx, pos_idx + 1]
        fp_out = fp_model(input_ids, output_hidden_states=True, use_cache=False)
        fp_hidden = fp_out.hidden_states

        refs.append(
            {
                "batch_idx": batch_idx,
                "input_ids": batch.detach().cpu(),
                "b_idx": b_idx.detach().cpu(),
                "pos_idx": pos_idx.detach().cpu(),
                "labels": labels.detach().cpu(),
                "hidden": [
                    fp_hidden[layer].detach().cpu() for layer in range(num_layers)
                ],
                "final_hidden": fp_hidden[-1].detach().cpu(),
                "final_logp": fp_out.logits[b_idx, pos_idx]
                .float()
                .log_softmax(dim=-1)
                .detach()
                .cpu(),
            }
        )

        del fp_out, fp_hidden, input_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return refs


@torch.no_grad()
def collect_metrics_from_references(
    fp_refs: list[dict[str, Any]],
    target_model: nn.Module,
    lenses: dict[str, nn.Module],
    tokenizer: Any,
    cli: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    num_layers = int(target_model.config.num_hidden_layers)
    layer_meters: list[dict[str, AverageMeter]] = [
        defaultdict(AverageMeter) for _ in range(num_layers)
    ]
    final_meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
    trajectory_payload: dict[str, Any] | None = None
    trajectory_layer_meters: list[dict[str, AverageMeter]] | None = None
    if cli.save_trajectories:
        if cli.trajectory_lens not in lenses:
            raise ValueError(
                f"--trajectory_lens {cli.trajectory_lens!r} is not available. "
                "Pass --tuned_lens_path or use --trajectory_lens logit."
            )
        if cli.trajectory_max_records < 0:
            raise ValueError("--trajectory_max_records must be non-negative")
        trajectory_topk = cli.trajectory_topk if cli.trajectory_topk is not None else cli.topk
        if trajectory_topk <= 0:
            raise ValueError("--trajectory_topk must be positive")
        trajectory_layer_meters = [
            defaultdict(AverageMeter) for _ in range(num_layers)
        ]
        trajectory_payload = {
            "lens": cli.trajectory_lens,
            "topk": int(trajectory_topk),
            "kl_threshold": float(cli.trajectory_kl_threshold),
            "records": [],
            "first_rows": [],
            "layer_stats": [],
        }

    target_model.eval()

    for ref in tqdm(fp_refs, desc=f"diagnostic {cli.target}"):
        batch_idx = int(ref["batch_idx"])
        input_ids = ref["input_ids"].to(device)
        b_idx = ref["b_idx"].to(device)
        pos_idx = ref["pos_idx"].to(device)
        labels = ref["labels"].to(device)

        target_out = target_model(input_ids, output_hidden_states=True, use_cache=False)
        target_hidden = target_out.hidden_states
        if len(ref["hidden"]) > len(target_hidden):
            raise RuntimeError(
                f"Hidden-state count mismatch: FP={len(ref['hidden'])} "
                f"target={len(target_hidden)}"
            )

        fp_final_hidden = ref["final_hidden"].to(device)
        final_sqerr = (fp_final_hidden.float() - target_hidden[-1].float()).pow(2)
        final_meters["final_hidden_mse"].update_sum(final_sqerr.sum(), final_sqerr.numel())

        fp_final_logp = ref["final_logp"].to(device)
        target_final_logp = target_out.logits[b_idx, pos_idx].float().log_softmax(dim=-1)
        final_ce_fp_values = F.nll_loss(
            fp_final_logp, labels, reduction="none"
        ).detach().cpu()
        final_ce_target_values = F.nll_loss(
            target_final_logp, labels, reduction="none"
        ).detach().cpu()
        update_distribution_metrics(
            final_meters,
            "final",
            fp_final_logp,
            target_final_logp,
            labels,
            cli.topk,
        )

        num_positions = int(labels.numel())
        first_top1_divergence: list[int | None] = [None] * num_positions
        first_topk_drop: list[int | None] = [None] * num_positions
        first_kl_threshold: list[int | None] = [None] * num_positions
        top1_agree_counts = [0] * num_positions
        topk_keep_counts = [0] * num_positions
        kl_sums = [0.0] * num_positions
        kl_maxes = [0.0] * num_positions
        saved_local_indices: list[int] = []
        saved_trajectories: dict[int, list[dict[str, Any]]] = {}
        if trajectory_payload is not None:
            remaining = int(cli.trajectory_max_records) - len(trajectory_payload["records"])
            saved_local_indices = list(range(max(0, min(remaining, num_positions))))
            saved_trajectories = {idx: [] for idx in saved_local_indices}

        for layer in range(num_layers):
            fp_h_full = ref["hidden"][layer].to(device)
            target_h_full = target_hidden[layer]
            sqerr = (fp_h_full.float() - target_h_full.float()).pow(2)
            layer_meters[layer]["hidden_mse"].update_sum(sqerr.sum(), sqerr.numel())

            fp_h = fp_h_full[b_idx, pos_idx]
            target_h = target_h_full[b_idx, pos_idx]

            for lens_name, lens in lenses.items():
                fp_logp = lens(fp_h, idx=layer).float().log_softmax(dim=-1)
                target_logp = lens(target_h, idx=layer).float().log_softmax(dim=-1)
                update_distribution_metrics(
                    layer_meters[layer],
                    lens_name,
                    fp_logp,
                    target_logp,
                    labels,
                    cli.topk,
                )

                if trajectory_payload is not None and lens_name == trajectory_payload["lens"]:
                    trajectory_topk = int(trajectory_payload["topk"])
                    layer_kl = kl_from_logp(fp_logp, target_logp)
                    fp_top1 = fp_logp.argmax(dim=-1)
                    target_top1 = target_logp.argmax(dim=-1)
                    top1_agree = fp_top1 == target_top1
                    target_topk = target_logp.topk(
                        min(trajectory_topk, target_logp.shape[-1]), dim=-1
                    ).indices
                    fp_top1_in_target_topk = (
                        target_topk == fp_top1.unsqueeze(-1)
                    ).any(dim=-1)
                    fp_top1_target_score = target_logp.gather(
                        -1, fp_top1.unsqueeze(-1)
                    ).squeeze(-1)
                    fp_top1_rank_in_target = (
                        target_logp > fp_top1_target_score.unsqueeze(-1)
                    ).sum(dim=-1) + 1

                    assert trajectory_layer_meters is not None
                    trajectory_layer_meters[layer]["top1_agreement"].update_values(
                        top1_agree.float()
                    )
                    trajectory_layer_meters[layer][
                        f"fp_top1_in_target_top{trajectory_topk}"
                    ].update_values(fp_top1_in_target_topk.float())
                    trajectory_layer_meters[layer]["fp_top1_rank_in_target"].update_values(
                        fp_top1_rank_in_target.float()
                    )
                    trajectory_layer_meters[layer]["kl_fp_to_target"].update_values(
                        layer_kl
                    )

                    layer_kl_cpu = layer_kl.detach().cpu()
                    top1_agree_cpu = top1_agree.detach().cpu()
                    topk_keep_cpu = fp_top1_in_target_topk.detach().cpu()
                    rank_cpu = fp_top1_rank_in_target.detach().cpu()
                    for local_idx in range(num_positions):
                        kl_value = float(layer_kl_cpu[local_idx].item())
                        kl_sums[local_idx] += kl_value
                        kl_maxes[local_idx] = max(kl_maxes[local_idx], kl_value)
                        if bool(top1_agree_cpu[local_idx].item()):
                            top1_agree_counts[local_idx] += 1
                        elif first_top1_divergence[local_idx] is None:
                            first_top1_divergence[local_idx] = layer

                        if bool(topk_keep_cpu[local_idx].item()):
                            topk_keep_counts[local_idx] += 1
                        elif first_topk_drop[local_idx] is None:
                            first_topk_drop[local_idx] = layer

                        if (
                            first_kl_threshold[local_idx] is None
                            and kl_value >= float(trajectory_payload["kl_threshold"])
                        ):
                            first_kl_threshold[local_idx] = layer

                    for local_idx in saved_local_indices:
                        fp_top1_id = int(fp_top1[local_idx].detach().cpu().item())
                        target_top1_id = int(target_top1[local_idx].detach().cpu().item())
                        target_rank = int(rank_cpu[local_idx].item())
                        fp_topk_entries = top_token_entries(
                            fp_logp[local_idx], tokenizer, trajectory_topk
                        )
                        target_topk_entries = top_token_entries(
                            target_logp[local_idx], tokenizer, trajectory_topk
                        )
                        fp_topk_ids = {entry["id"] for entry in fp_topk_entries}
                        target_topk_ids = {entry["id"] for entry in target_topk_entries}
                        saved_trajectories[local_idx].append(
                            {
                                "layer": layer,
                                "kl_fp_to_target": float(layer_kl_cpu[local_idx].item()),
                                "top1_agree": bool(top1_agree_cpu[local_idx].item()),
                                f"fp_top1_in_target_top{trajectory_topk}": bool(
                                    topk_keep_cpu[local_idx].item()
                                ),
                                f"top{trajectory_topk}_overlap": (
                                    len(fp_topk_ids & target_topk_ids)
                                    / float(min(trajectory_topk, fp_logp.shape[-1]))
                                ),
                                "fp_top1_rank_in_target": target_rank,
                                "fp_top1_id": fp_top1_id,
                                "fp_top1_token": decode_token_id(tokenizer, fp_top1_id),
                                "fp_top1_prob": float(
                                    fp_logp[local_idx, fp_top1_id]
                                    .exp()
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "target_top1_id": target_top1_id,
                                "target_top1_token": decode_token_id(
                                    tokenizer, target_top1_id
                                ),
                                "target_top1_prob": float(
                                    target_logp[local_idx, target_top1_id]
                                    .exp()
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "fp_topk": fp_topk_entries,
                                "target_topk": target_topk_entries,
                            }
                        )

            del fp_h_full

        if trajectory_payload is not None:
            labels_cpu = labels.detach().cpu()
            b_idx_cpu = b_idx.detach().cpu()
            pos_idx_cpu = pos_idx.detach().cpu()
            for local_idx in range(num_positions):
                sample_row = int(b_idx_cpu[local_idx].item())
                position = int(pos_idx_cpu[local_idx].item())
                label_id = int(labels_cpu[local_idx].item())
                final_ce_fp = float(final_ce_fp_values[local_idx].item())
                final_ce_target = float(final_ce_target_values[local_idx].item())
                first_row = {
                    "sample_id": batch_idx,
                    "batch_row": sample_row,
                    "position": position,
                    "label_id": label_id,
                    "label_token": decode_token_id(tokenizer, label_id),
                    "final_ce_fp": final_ce_fp,
                    "final_ce_target": final_ce_target,
                    "final_ce_delta": final_ce_target - final_ce_fp,
                    "first_top1_divergence_layer": maybe_int(
                        first_top1_divergence[local_idx]
                    ),
                    f"first_fp_top1_drop_from_target_top{trajectory_payload['topk']}_layer": maybe_int(
                        first_topk_drop[local_idx]
                    ),
                    "first_kl_threshold_layer": maybe_int(
                        first_kl_threshold[local_idx]
                    ),
                    "top1_agreement_rate": top1_agree_counts[local_idx]
                    / float(num_layers),
                    f"fp_top1_in_target_top{trajectory_payload['topk']}_rate": topk_keep_counts[
                        local_idx
                    ]
                    / float(num_layers),
                    "mean_kl_fp_to_target": kl_sums[local_idx] / float(num_layers),
                    "max_kl_fp_to_target": kl_maxes[local_idx],
                }
                trajectory_payload["first_rows"].append(first_row)

                if local_idx in saved_trajectories:
                    current_id = int(input_ids[sample_row, position].detach().cpu().item())
                    context_start = max(
                        0, position - int(cli.trajectory_context_tokens) + 1
                    )
                    record = dict(first_row)
                    record.update(
                        {
                            "input_token_id": current_id,
                            "input_token": decode_token_id(tokenizer, current_id),
                            "context_tail": decode_token_ids(
                                tokenizer,
                                input_ids[sample_row, context_start : position + 1],
                            ),
                            "trajectory": saved_trajectories[local_idx],
                        }
                    )
                    trajectory_payload["records"].append(record)

        del target_out, target_hidden, input_ids, fp_final_hidden
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    layer_rows = []
    for layer, meters in enumerate(layer_meters):
        row: dict[str, Any] = {"layer": layer}
        row.update({name: meter.avg for name, meter in sorted(meters.items())})
        layer_rows.append(row)

    final_row = {name: meter.avg for name, meter in sorted(final_meters.items())}
    if trajectory_payload is not None:
        assert trajectory_layer_meters is not None
        for layer, meters in enumerate(trajectory_layer_meters):
            row: dict[str, Any] = {"layer": layer}
            row.update({name: meter.avg for name, meter in sorted(meters.items())})
            trajectory_payload["layer_stats"].append(row)
        trajectory_payload["summary"] = build_trajectory_summary(
            trajectory_payload,
            num_layers=num_layers,
        )
    return layer_rows, final_row, trajectory_payload


def layer_histogram(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter("none" if row.get(key) is None else str(row.get(key)) for row in rows))


def average_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def divergence_group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "final_ce_fp": average_or_none(rows, "final_ce_fp"),
        "final_ce_target": average_or_none(rows, "final_ce_target"),
        "final_ce_delta": average_or_none(rows, "final_ce_delta"),
        "mean_kl_fp_to_target": average_or_none(rows, "mean_kl_fp_to_target"),
        "max_kl_fp_to_target": average_or_none(rows, "max_kl_fp_to_target"),
        "top1_agreement_rate": average_or_none(rows, "top1_agreement_rate"),
    }


def build_trajectory_summary(payload: dict[str, Any], num_layers: int) -> dict[str, Any]:
    rows = payload["first_rows"]
    topk = int(payload["topk"])
    topk_drop_key = f"first_fp_top1_drop_from_target_top{topk}_layer"
    midpoint = num_layers // 2

    any_top1 = [
        row for row in rows if row.get("first_top1_divergence_layer") is not None
    ]
    no_top1 = [
        row for row in rows if row.get("first_top1_divergence_layer") is None
    ]
    early_top1 = [
        row
        for row in rows
        if row.get("first_top1_divergence_layer") is not None
        and int(row["first_top1_divergence_layer"]) <= midpoint
    ]
    any_topk_drop = [
        row for row in rows if row.get(topk_drop_key) is not None
    ]
    any_kl_threshold = [
        row for row in rows if row.get("first_kl_threshold_layer") is not None
    ]

    return {
        "lens": payload["lens"],
        "topk": topk,
        "kl_threshold": payload["kl_threshold"],
        "num_layers": num_layers,
        "midpoint_layer": midpoint,
        "num_diagnostic_tokens": len(rows),
        "num_saved_trajectory_records": len(payload["records"]),
        "first_top1_divergence_histogram": layer_histogram(
            rows, "first_top1_divergence_layer"
        ),
        f"first_fp_top1_drop_from_target_top{topk}_histogram": layer_histogram(
            rows, topk_drop_key
        ),
        "first_kl_threshold_histogram": layer_histogram(
            rows, "first_kl_threshold_layer"
        ),
        "groups": {
            "all": divergence_group_stats(rows),
            "any_top1_divergence": divergence_group_stats(any_top1),
            "no_top1_divergence": divergence_group_stats(no_top1),
            "early_top1_divergence": divergence_group_stats(early_top1),
            f"any_fp_top1_drop_from_target_top{topk}": divergence_group_stats(
                any_topk_drop
            ),
            "any_kl_threshold": divergence_group_stats(any_kl_threshold),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    if "layer" in fieldnames:
        fieldnames.remove("layer")
        fieldnames.insert(0, "layer")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_trajectory_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    write_jsonl(output_dir / "trajectory_records.jsonl", payload["records"])
    write_csv(output_dir / "trajectory_first_divergence.csv", payload["first_rows"])
    write_csv(output_dir / "trajectory_layer_stats.csv", payload["layer_stats"])
    with (output_dir / "trajectory_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload["summary"], handle, indent=2, ensure_ascii=False)


def maybe_plot(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("Skipping plot because matplotlib is unavailable: %s", exc)
        return

    layers = [row["layer"] for row in rows]
    fig, ax_mse = plt.subplots(figsize=(9, 4.8))
    ax_mse.plot(layers, [row.get("hidden_mse") for row in rows], marker="o", label="hidden MSE")
    ax_mse.set_xlabel("lens layer boundary")
    ax_mse.set_ylabel("hidden MSE")
    ax_mse.grid(alpha=0.25)

    ax_kl = ax_mse.twinx()
    for key in sorted(rows[0].keys()):
        if key.endswith("_kl_fp_to_target"):
            ax_kl.plot(layers, [row.get(key) for row in rows], marker=".", label=key)
    ax_kl.set_ylabel("KL(fp || target)")

    lines, labels = ax_mse.get_legend_handles_labels()
    lines2, labels2 = ax_kl.get_legend_handles_labels()
    ax_mse.legend(lines + lines2, labels + labels2, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "layer_metrics.png", dpi=180)
    plt.close(fig)


def maybe_plot_trajectory(output_dir: Path, payload: dict[str, Any]) -> None:
    records = payload.get("records", [])
    if not records:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("Skipping trajectory plot because matplotlib is unavailable: %s", exc)
        return

    sorted_records = sorted(
        records,
        key=lambda row: (
            row["first_top1_divergence_layer"]
            if row["first_top1_divergence_layer"] is not None
            else 10**9,
            row["sample_id"],
            row["position"],
        ),
    )
    matrix = np.array(
        [
            [1.0 if step["top1_agree"] else 0.0 for step in row["trajectory"]]
            for row in sorted_records
        ],
        dtype=np.float32,
    )
    if matrix.size == 0:
        return

    width = max(7.0, matrix.shape[1] * 0.35)
    height = min(14.0, max(3.0, matrix.shape[0] * 0.12 + 1.8))
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_xlabel("lens layer boundary")
    ax.set_ylabel("saved token trajectory")
    ax.set_title(f"{payload['lens']} lens top-1 agreement")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels(
        [step["layer"] for step in sorted_records[0]["trajectory"]],
        fontsize=7,
    )
    if matrix.shape[0] <= 40:
        ax.set_yticks(range(matrix.shape[0]))
        ax.set_yticklabels(
            [
                f"{row['sample_id']}:{row['position']}->{row['label_token']}"
                for row in sorted_records
            ],
            fontsize=6,
        )
    else:
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["diverged", "agree"])
    fig.tight_layout()
    fig.savefig(output_dir / "trajectory_top1_agreement.png", dpi=180)
    plt.close(fig)


def namespace_to_jsonable(namespace: argparse.Namespace | SimpleNamespace) -> dict[str, Any]:
    result = vars(namespace).copy()
    for key, value in list(result.items()):
        if isinstance(value, Path):
            result[key] = str(value)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    cli = parse_args()
    if cli.trajectory_topk is not None and cli.trajectory_topk <= 0:
        raise ValueError("--trajectory_topk must be positive")
    if cli.trajectory_kl_threshold < 0:
        raise ValueError("--trajectory_kl_threshold must be non-negative")
    set_seed(cli.seed)
    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cli.device)

    LOGGER.info("Loading FP model")
    fp_lm = build_lm(cli)
    fp_lm._device = device
    fp_lm.model.to(device)
    fp_lm.model.config.use_cache = False

    LOGGER.info("Loading lenses")
    lenses = build_lenses(cli, fp_lm.model, device)

    LOGGER.info("Building diagnostic batches")
    batches = build_diagnostic_batches(cli)

    if cli.sequential:
        LOGGER.info("Collecting FP references in sequential mode")
        fp_refs = collect_fp_references(fp_lm.model, batches, cli, device)
        tokenizer = fp_lm.tokenizer
        del fp_lm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        LOGGER.info("Loading target model for %s", cli.target)
        target_lm = build_lm(cli)
        target_quant_args = quantize_target_lm(target_lm, cli, device)

        LOGGER.info("Collecting metrics from FP references")
        layer_rows, final_metrics, trajectory_payload = collect_metrics_from_references(
            fp_refs,
            target_lm.model,
            lenses,
            tokenizer,
            cli,
            device,
        )
    else:
        LOGGER.info("Loading target model for %s", cli.target)
        target_lm = build_lm(cli)
        target_quant_args = quantize_target_lm(target_lm, cli, device)

        LOGGER.info("Collecting metrics")
        layer_rows, final_metrics, trajectory_payload = collect_metrics(
            fp_lm.model,
            target_lm.model,
            lenses,
            fp_lm.tokenizer,
            batches,
            cli,
            device,
        )

    write_csv(output_dir / "layer_metrics.csv", layer_rows)
    summary = {
        "target": cli.target,
        "model": cli.model,
        "net": cli.net or infer_net(cli.model),
        "lenses": sorted(lenses.keys()),
        "layer_index_note": (
            "layer 0 is the embedding output before block 0; layer k is the "
            "boundary after k transformer blocks. The final block output is "
            "covered by final_* metrics."
        ),
        "diagnostic_args": namespace_to_jsonable(cli),
        "quant_args": namespace_to_jsonable(target_quant_args),
        "final_metrics": final_metrics,
        "layer_metrics": layer_rows,
    }
    if trajectory_payload is not None:
        summary["trajectory_summary"] = trajectory_payload["summary"]
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    if trajectory_payload is not None:
        write_trajectory_outputs(output_dir, trajectory_payload)

    if cli.plot:
        maybe_plot(output_dir, layer_rows)
        if trajectory_payload is not None:
            maybe_plot_trajectory(output_dir, trajectory_payload)

    LOGGER.info("Wrote %s and %s", output_dir / "summary.json", output_dir / "layer_metrics.csv")


if __name__ == "__main__":
    main()
