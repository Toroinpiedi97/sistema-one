"""Stimatore deterministico di memoria & KV cache per Qwen4-35B-A3B.

Geometria misurata (da Niko1221/Strata `qwen4_fit.py` & `docs/QWEN4_35B.md`, MIT):
- 10 layer full-attention (2 KV heads x 256 head_dim):
    fp16 = 20,480 B/tok | q8_0/int8/fp8 = 10,560 B/tok | k8v4 = 8,160 B/tok | q4_0 = 5,760 B/tok
- 30 layer Gated DeltaNet: stato fisso ~63 MiB per slot (`-np`)
- Tabella PLE/Engram (`per_layer_token_embd`): ~11.5 GiB su NVMe in mmap pigro quando
  `-ot per_layer_token_embd=CPU` + `--load-mode mmap` sono configurati.
"""
from __future__ import annotations

from typing import Any

KV_BYTES_PER_TOKEN: dict[str, int] = {
    "fp16": 20_480,
    "f16": 20_480,
    "bf16": 20_480,
    "q8_0": 10_560,
    "int8": 10_560,
    "fp8": 10_560,
    "k8v4": 8_160,
    "q4_0": 5_760,
    "q4_1": 6_400,
}

GDN_FIXED_STATE_GIB: float = 63.0 / 1024.0
DEFAULT_PLE_MMAP_GIB: float = 11.5
CUDA_OVERHEAD_GIB: float = 0.85
GB_TO_GIB: float = 1_000_000_000.0 / float(1024**3)


def extract_ctx_and_kv_from_args(args: list[str]) -> tuple[int, str, int, bool]:
    """Estrae (context_tokens, kv_type, parallel_slots, ple_mmap_active) da una lista di flag llama-server."""
    ctx_tokens = 32768
    kv_type = "q8_0"
    slots = 1
    has_mmap = False
    has_ple_cpu = False

    i = 0
    while i < len(args):
        tok = str(args[i]).strip()
        val: str | None = None
        key = tok
        if "=" in tok and tok.startswith("-"):
            key, val = tok.split("=", 1)
            step = 1
        elif i + 1 < len(args):
            val = str(args[i + 1]).strip()
            step = 2
        else:
            step = 1

        if key in ("-c", "--ctx-size", "--fit-ctx") and val and val.isdigit():
            ctx_tokens = int(val)
            i += step
            continue
        if key in ("-ctk", "--cache-type-k") and val:
            kv_type = val.lower()
            i += step
            continue
        if key in ("-np", "--parallel") and val and val.isdigit():
            slots = max(1, int(val))
            i += step
            continue
        if key == "--load-mode" and val and val.lower() == "mmap":
            has_mmap = True
            i += step
            continue
        if key in ("-ot", "--override-tensor") and val and "per_layer_token_embd" in val:
            has_ple_cpu = True
            i += step
            continue
        i += 1

    return ctx_tokens, kv_type, slots, (has_mmap and has_ple_cpu)


def estimate_kv_cache_gib(context_tokens: int, kv_type: str = "q8_0", parallel_slots: int = 1) -> tuple[float, float]:
    """Restituisce (kv_attention_gib, gdn_state_gib) per Qwen4-35B-A3B."""
    bpt = KV_BYTES_PER_TOKEN.get(kv_type.lower(), KV_BYTES_PER_TOKEN["q8_0"])
    kv_gib = (max(0, context_tokens) * bpt) / float(1024**3)
    gdn_gib = GDN_FIXED_STATE_GIB * max(1, parallel_slots)
    return kv_gib, gdn_gib


def estimate_model_fit(
    preset: dict[str, Any],
    variant_name: str,
    *,
    vram_free_gib: float | None,
    ram_free_gib: float,
    commit_avail_gib: float | None = None,
) -> dict[str, Any]:
    """Valuta se la variante del preset entra comodamente su VRAM + RAM + Windows commit limit."""
    variants = preset.get("variants") or {}
    var = variants.get(variant_name) or {}
    expected_gb = float(var.get("expected_size_gb", 0.0) or 0.0)
    disk_gib = expected_gb * GB_TO_GIB

    merged_args = [str(a) for a in (preset.get("base_args") or [])] + [str(a) for a in (var.get("extra_args") or [])]
    ctx_tokens, kv_type, slots, ple_mmap = extract_ctx_and_kv_from_args(merged_args)
    kv_gib, gdn_gib = estimate_kv_cache_gib(ctx_tokens, kv_type, slots)

    # Per GGUF Qwen4 reali (>20 GiB) con -ot per_layer_token_embd=CPU + mmap, ~11.5 GiB restano in mmap pigro su NVMe
    ple_mmap_gib = min(DEFAULT_PLE_MMAP_GIB, disk_gib * 0.35) if (ple_mmap and disk_gib >= 20.0) else 0.0
    active_weights_gib = max(0.0, disk_gib - ple_mmap_gib)

    usable_vram_gib = max(0.0, (vram_free_gib if vram_free_gib is not None else 0.0) - CUDA_OVERHEAD_GIB - kv_gib - gdn_gib)
    vram_weights_gib = min(active_weights_gib, usable_vram_gib) if vram_free_gib is not None else 0.0
    ram_spill_gib = max(0.0, active_weights_gib - vram_weights_gib)

    # Stima prudente del working set host (peso spillato in RAM + overhead mmap/pagecache minimo 1.5 GiB)
    ple_resident_hint_gib = 1.5 if ple_mmap_gib > 0 else 0.0
    estimated_host_ram_gib = ram_spill_gib + ple_resident_hint_gib + (0.0 if vram_free_gib is not None else (kv_gib + gdn_gib))
    ram_headroom_gib = ram_free_gib - estimated_host_ram_gib

    warnings: list[str] = []
    if vram_free_gib is not None and vram_free_gib < (kv_gib + gdn_gib + CUDA_OVERHEAD_GIB + 1.0):
        warnings.append(f"VRAM libera molto bassa ({vram_free_gib:.1f} GiB) per KV+runtime")

    if commit_avail_gib is not None and commit_avail_gib < (estimated_host_ram_gib + 2.0):
        warnings.append(
            f"Commit Windows residuo basso ({commit_avail_gib:.1f} GiB vs ~{estimated_host_ram_gib + 2.0:.1f} GiB richiesti)"
        )

    if ram_headroom_gib < 2.0 or (commit_avail_gib is not None and commit_avail_gib < estimated_host_ram_gib):
        fit_label = "no_fit"
        fit_text = "Non entra / Rischio OOM"
        if ram_headroom_gib < 2.0:
            warnings.append(
                f"RAM residua stimata {ram_headroom_gib:.1f} GiB (< 2.0 GiB di sicurezza) su {variant_name}"
            )
    elif ram_headroom_gib < 4.5 or warnings:
        fit_label = "tight"
        fit_text = "Stretto"
    else:
        fit_label = "fits"
        fit_text = "Entra bene"

    return {
        "variant": variant_name,
        "fit_label": fit_label,
        "fit_text": fit_text,
        "context_tokens": ctx_tokens,
        "kv_type": kv_type,
        "parallel_slots": slots,
        "kv_cache_gib": round(kv_gib, 3),
        "gdn_state_gib": round(gdn_gib, 3),
        "ple_mmap_gib": round(ple_mmap_gib, 2),
        "disk_gb": round(expected_gb, 2),
        "estimated_vram_gib": round(vram_weights_gib + kv_gib + gdn_gib + (CUDA_OVERHEAD_GIB if vram_free_gib is not None else 0.0), 2),
        "estimated_ram_spill_gib": round(ram_spill_gib, 2),
        "estimated_host_ram_gib": round(estimated_host_ram_gib, 2),
        "ram_headroom_gib": round(ram_headroom_gib, 2),
        "warnings": warnings,
    }
