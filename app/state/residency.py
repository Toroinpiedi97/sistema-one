from __future__ import annotations

import asyncio
import logging
import shlex
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.config import BackendKind, RouterConfig, RoutingMode, System1Config, System1Engine, TierConfig
from app.schemas import TierName

logger = logging.getLogger("sysrouter.residency")


class ResidencyManager:
    """Coordina la residenza in VRAM in modo bidirezionale e thread/task-safe."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._cond = asyncio.Condition()
        self._resident_tier: TierName | None = None
        self._active_users: int = 0
        self._switching: bool = False

    @property
    def resident_tier(self) -> TierName | None:
        return self._resident_tier

    async def ensure_ollama_worker_context(self, worker_cfg: TierConfig) -> None:
        """
        Bug 4 fix: /v1 di Ollama ignora num_ctx. Verifica e, se configurato
        un derived_alias con num_ctx, crea/aggiorna il modello locale via /api/create.
        """
        if not worker_cfg.is_local or worker_cfg.backend != BackendKind.OLLAMA or not worker_cfg.num_ctx:
            return

        ollama_base = worker_cfg.base_url.removesuffix("/v1").rstrip("/")
        target_alias = worker_cfg.derived_alias
        if not target_alias:
            logger.warning(
                "worker_fast non ha derived_alias: assicurati che OLLAMA_CONTEXT_LENGTH=%d sia impostato",
                worker_cfg.num_ctx,
            )
            return

        try:
            resp = await self._client.post(
                f"{ollama_base}/api/create",
                json={
                    "model": target_alias,
                    "from": worker_cfg.model,
                    "parameters": {"num_ctx": worker_cfg.num_ctx},
                    "stream": False,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            logger.info(
                "Preflight Ollama OK: alias '%s' da '%s' con num_ctx=%d",
                target_alias,
                worker_cfg.model,
                worker_cfg.num_ctx,
            )
        except Exception as exc:
            logger.warning(
                "Impossibile creare alias '%s' (%s): verrà usato '%s'. Imposta OLLAMA_CONTEXT_LENGTH=%d!",
                target_alias,
                exc,
                worker_cfg.model,
                worker_cfg.num_ctx,
            )

    async def warmup_system1(self, s1: System1Config) -> None:
        if not s1.enabled:
            return
        if s1.engine == System1Engine.LAYA:
            target = s1.laya_endpoint or f"in-process ({s1.laya_model}/{s1.laya_subfolder} on {s1.laya_device})"
            logger.info("System 1 configurato con motore Laya: %s", target)
            return
        try:
            resp = await self._client.post(
                f"{s1.base_url.rstrip('/')}/api/generate",
                json={
                    "model": s1.model,
                    "prompt": "",
                    "keep_alive": s1.keep_alive,
                    "options": {"num_gpu": s1.num_gpu, "num_ctx": s1.num_ctx},
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            loc = "CPU" if s1.num_gpu == 0 else "GPU"
            logger.info("System 1 pronto (%s su %s)", s1.model, loc)
        except Exception as exc:
            logger.warning("Warmup System 1 fallito (%s): %s", s1.model, exc)

    async def evict_ollama_model(self, ollama_base_url: str, model_name: str, verify_timeout_s: float = 4.0) -> bool:
        """Scarica un modello Ollama (usato sia per cambio tier sia per hot-reload di System 1)."""
        base = ollama_base_url.removesuffix("/v1").rstrip("/")
        try:
            resp = await self._client.post(
                f"{base}/api/generate",
                json={"model": model_name, "prompt": "", "keep_alive": 0},
                timeout=5.0,
            )
            if resp.status_code != 200:
                return False
        except Exception as exc:
            logger.debug("Eviction Ollama saltata per %s: %s", model_name, exc)
            return False

        # Verifica attiva su /api/ps che il modello non sia più residente prima di allocare l'altro motore
        deadline = asyncio.get_running_loop().time() + verify_timeout_s
        while asyncio.get_running_loop().time() < deadline:
            try:
                ps = await self._client.get(f"{base}/api/ps", timeout=2.0)
                if ps.status_code == 200:
                    loaded = [m.get("name", "") for m in ps.json().get("models", [])]
                    if not any(model_name in name for name in loaded):
                        return True
            except Exception:
                return True
            await asyncio.sleep(0.15)
        return True

    async def _release_architect_backend(self, cfg: RouterConfig) -> bool:
        """Hook bidirezionale: rilascia la VRAM di Colibri al rientro su worker_fast."""
        res = cfg.residency
        if res.architect_release_url:
            try:
                resp = await self._client.post(res.architect_release_url, timeout=5.0)
                if resp.status_code < 400:
                    logger.info("Residency: rilasciata VRAM architect via HTTP hook")
                    return True
            except Exception as exc:
                logger.warning("HTTP release hook architect fallito: %s", exc)

        if res.architect_release_cmd:
            try:
                args = shlex.split(res.architect_release_cmd)
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(proc.wait(), timeout=6.0)
                logger.info("Residency: rilasciata VRAM architect via comando '%s'", res.architect_release_cmd)
                return True
            except Exception as exc:
                logger.warning("CMD release hook architect fallito: %s", exc)
        return False

    async def _probe_backend_health(self, spec: Any) -> dict[str, Any]:
        urls = [spec.health_url]
        if spec.fallback_health_url and spec.fallback_health_url not in urls:
            urls.append(spec.fallback_health_url)
        last_status: int | None = None
        last_url = urls[0]
        for url in urls:
            last_url = url
            try:
                resp = await self._client.get(url, timeout=2.0)
                last_status = resp.status_code
                if resp.status_code == 200:
                    return {"reachable": True, "status_code": 200, "health_url": url}
            except Exception:
                continue
        return {"reachable": False, "status_code": last_status, "health_url": last_url}

    async def health_check(self, cfg: RouterConfig, active_backend: Any | None = None) -> dict[str, Any]:
        """Verifica lo stato dei backend configurati tramite BackendSpec unificato."""
        from app.backends.spec import spec_from_tier_config

        uses_ollama = any(tc.backend == BackendKind.OLLAMA for tc in cfg.tiers.values()) or (
            cfg.system1.enabled and cfg.system1.engine == System1Engine.OLLAMA_LOGPROBS
        )
        ollama_ok: bool | None = None
        loaded_models: list[str] = []
        if uses_ollama:
            ollama_base = cfg.residency.ollama_url.removesuffix("/v1").rstrip("/")
            ollama_ok = False
            try:
                ps = await self._client.get(f"{ollama_base}/api/ps", timeout=2.0)
                if ps.status_code == 200:
                    ollama_ok = True
                    loaded_models = [m.get("name", "") for m in ps.json().get("models", [])]
            except Exception:
                pass

        worker_cfg = cfg.tiers.get(TierName.WORKER_FAST)
        probe_spec = active_backend or (
            spec_from_tier_config(worker_cfg, cfg.thinking_budget)
            if worker_cfg is not None and worker_cfg.backend != BackendKind.OLLAMA
            else None
        )
        backend_probe = await self._probe_backend_health(probe_spec) if probe_spec is not None else None

        result: dict[str, Any] = {
            "routing_mode": cfg.routing_mode.value,
            "ollama_reachable": ollama_ok,
            "ollama_loaded_models": loaded_models,
            "resident_tier": self._resident_tier.value if self._resident_tier else None,
            "active_local_streams": self._active_users,
            "tiers": {
                t.value: {
                    "model": tc.effective_model,
                    "backend": tc.backend.value,
                    "is_local": tc.is_local,
                }
                for t, tc in cfg.tiers.items()
            },
        }
        if probe_spec is not None and backend_probe is not None:
            result["backend_health"] = {
                "engine": probe_spec.name,
                "binary_name": probe_spec.binary_name,
                "model_id": probe_spec.model_id,
                **backend_probe,
            }
            if worker_cfg is not None and worker_cfg.backend == BackendKind.LLAMA_CPP:
                result["llama_cpp"] = {
                    TierName.WORKER_FAST.value: {
                        "reachable": backend_probe["reachable"],
                        "status_code": backend_probe["status_code"],
                    }
                }
        return result

    @asynccontextmanager
    async def acquire_tier(
        self,
        target: TierName,
        cfg: RouterConfig,
        *,
        is_consult: bool = False,
    ) -> AsyncIterator[bool]:
        """
        Context manager tier-aware:
        - In modalità `unified` (modello singolo) o su tier remoto (`is_local=False`): bypass immediato senza eviction.
        - In modalità `dual_tier` locale: concorrenza libera sullo stesso tier, cambio tier serializzato con eviction.
        """
        if cfg.routing_mode == RoutingMode.UNIFIED:
            self._resident_tier = TierName.WORKER_FAST
            yield False
            return

        target_cfg = cfg.tiers.get(target)
        if target_cfg is not None and not target_cfg.is_local:
            yield False
            return

        switched = False
        async with self._cond:
            while self._switching or (
                self._resident_tier is not None
                and self._resident_tier != target
                and self._active_users > 0
            ):
                await self._cond.wait()

            if self._resident_tier != target:
                self._switching = True
                prev = self._resident_tier
                try:
                    if target == TierName.ARCHITECT_MOE:
                        should_evict = (
                            cfg.residency.evict_worker_on_consult
                            if is_consult
                            else cfg.residency.evict_worker_on_architect
                        )
                        worker_cfg = cfg.tiers.get(TierName.WORKER_FAST)
                        if (
                            should_evict
                            and worker_cfg
                            and worker_cfg.is_local
                            and worker_cfg.backend == BackendKind.OLLAMA
                        ):
                            await self.evict_ollama_model(
                                cfg.residency.ollama_url,
                                worker_cfg.effective_model,
                                verify_timeout_s=cfg.residency.evict_verify_timeout_s,
                            )
                            switched = True
                    elif target == TierName.WORKER_FAST and prev == TierName.ARCHITECT_MOE:
                        released = await self._release_architect_backend(cfg)
                        switched = released or (prev is not None)
                    self._resident_tier = target
                finally:
                    self._switching = False
                    self._cond.notify_all()

            self._active_users += 1

        try:
            yield switched
        finally:
            async with self._cond:
                self._active_users -= 1
                if self._active_users == 0:
                    self._cond.notify_all()
