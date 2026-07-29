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
from collections import defaultdict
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
        "--attn_implementation",
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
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
    batches: list[torch.Tensor],
    cli: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    num_layers = int(fp_model.config.num_hidden_layers)
    layer_meters: list[dict[str, AverageMeter]] = [
        defaultdict(AverageMeter) for _ in range(num_layers)
    ]
    final_meters: dict[str, AverageMeter] = defaultdict(AverageMeter)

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
        update_distribution_metrics(
            final_meters,
            "final",
            fp_final_logp,
            target_final_logp,
            labels,
            cli.topk,
        )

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

        del fp_out, target_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    layer_rows = []
    for layer, meters in enumerate(layer_meters):
        row: dict[str, Any] = {"layer": layer}
        row.update({name: meter.avg for name, meter in sorted(meters.items())})
        layer_rows.append(row)

    final_row = {name: meter.avg for name, meter in sorted(final_meters.items())}
    return layer_rows, final_row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()})
    if "layer" in fieldnames:
        fieldnames.remove("layer")
        fieldnames.insert(0, "layer")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


def namespace_to_jsonable(namespace: argparse.Namespace | SimpleNamespace) -> dict[str, Any]:
    result = vars(namespace).copy()
    for key, value in list(result.items()):
        if isinstance(value, Path):
            result[key] = str(value)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    cli = parse_args()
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

    LOGGER.info("Loading target model for %s", cli.target)
    target_lm = build_lm(cli)
    target_quant_args = quantize_target_lm(target_lm, cli, device)

    LOGGER.info("Building diagnostic batches")
    batches = build_diagnostic_batches(cli)

    LOGGER.info("Collecting metrics")
    layer_rows, final_metrics = collect_metrics(
        fp_lm.model,
        target_lm.model,
        lenses,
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
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    if cli.plot:
        maybe_plot(output_dir, layer_rows)

    LOGGER.info("Wrote %s and %s", output_dir / "summary.json", output_dir / "layer_metrics.csv")


if __name__ == "__main__":
    main()
