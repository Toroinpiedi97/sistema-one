from __future__ import annotations

from pathlib import Path

import yaml

from app.config import ConfigManager, RoutingMode, ThinkingParamMode
from app.schemas import TierName

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _assert_no_unsafe_mtp(args: list[object], context: str) -> None:
    strs = [str(a) for a in args]
    for idx, tok in enumerate(strs):
        if tok.startswith("--spec-draft-n-max="):
            depth = int(tok.split("=", 1)[1])
            assert depth <= 1, f"{context}: guardrail #33673 violato (depth={depth} >= 2)"
        elif tok == "--spec-draft-n-max" and idx + 1 < len(strs):
            depth = int(strs[idx + 1])
            assert depth <= 1, f"{context}: guardrail #33673 violato (depth={depth} >= 2)"


def test_all_model_presets_respect_safety_guardrails() -> None:
    preset_files = sorted((_REPO_ROOT / "profiles" / "models").glob("*.yaml"))
    assert preset_files, "Almeno un preset modello deve essere presente in profiles/models/"

    for preset_file in preset_files:
        data = yaml.safe_load(preset_file.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert int(data.get("min_llama_build", 0)) >= 12969, f"{preset_file.name}: min_llama_build >= 12969 richiesto"

        base_args = [str(a) for a in data.get("base_args", [])]
        assert "--no-mmproj" in base_args, f"{preset_file.name}: --no-mmproj obbligatorio in base_args"
        assert all("\n" not in a and "\r" not in a for a in base_args), (
            f"{preset_file.name}: base_args non deve contenere newline letterali (Windows-safe)"
        )
        _assert_no_unsafe_mtp(base_args, f"{preset_file.name}:base_args")

        variants = data.get("variants") or {}
        assert variants, f"{preset_file.name}: nessuna variante definita"
        for vname, vcfg in variants.items():
            assert vcfg.get("repo_id"), f"{preset_file.name}:{vname} manca repo_id"
            assert str(vcfg.get("filename", "")).endswith(".gguf"), f"{preset_file.name}:{vname} deve puntare a .gguf"
            if vcfg.get("files"):
                raw_files = vcfg["files"]
                assert isinstance(raw_files, list) and len(raw_files) >= 1
                first = raw_files[0]["filename"] if isinstance(raw_files[0], dict) else raw_files[0]
                assert str(first) == str(vcfg["filename"]), (
                    f"{preset_file.name}:{vname} primo shard '{first}' diverso da filename"
                )
                for entry in raw_files:
                    fname = entry["filename"] if isinstance(entry, dict) else entry
                    assert str(fname).endswith(".gguf"), f"{preset_file.name}:{vname} shard non .gguf: {fname}"
            assert float(vcfg.get("expected_size_gb", 0)) > 0, f"{preset_file.name}:{vname} expected_size_gb > 0"
            _assert_no_unsafe_mtp(vcfg.get("extra_args", []), f"{preset_file.name}:variants.{vname}")

        for tname, targs in (data.get("tune_grid") or {}).items():
            _assert_no_unsafe_mtp(targs or [], f"{preset_file.name}:tune_grid.{tname}")

        router_cfg_rel = data.get("router_config")
        if router_cfg_rel:
            router_cfg = ConfigManager(_REPO_ROOT / str(router_cfg_rel)).current
            assert int(data.get("llama_port", 8081)) != router_cfg.port, (
                f"{preset_file.name}: collisione porta tra llama_port e router_config.port"
            )


def test_all_router_configs_valid_loopback_and_safe_defaults() -> None:
    cfg_paths = [_REPO_ROOT / "config.yaml", *sorted((_REPO_ROOT / "profiles").glob("config*.yaml"))]
    assert len(cfg_paths) >= 4

    for cfg_path in cfg_paths:
        cfg = ConfigManager(cfg_path).current
        assert cfg.host in _LOOPBACK_HOSTS, f"{cfg_path.name}: host deve essere loopback (trovato {cfg.host})"
        assert cfg.optimizer.auto_optimize_on_start is False, (
            f"{cfg_path.name}: auto_optimize_on_start deve essere False"
        )

    omen_cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    assert omen_cfg.routing_mode == RoutingMode.UNIFIED
    assert omen_cfg.store_probe_for_training is True
    assert omen_cfg.pruning.enabled is False
    assert omen_cfg.consult.enabled is False
    assert omen_cfg.tool_trimming.enabled is False
    assert omen_cfg.thinking_budget.enabled is True
    assert omen_cfg.output_budget.enabled is False
    assert omen_cfg.output_budget.apply_max_tokens_cap is False
    assert omen_cfg.tiers[TierName.WORKER_FAST].thinking_param_mode == ThinkingParamMode.NONE
    assert omen_cfg.tps_alert_threshold >= 20.0
