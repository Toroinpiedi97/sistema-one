from __future__ import annotations

from typing import Any

from app.config import ToolTrimmingConfig
from app.router.inspector import classify_message
from app.schemas import ToolProfile, TurnKind, estimate_tools_tokens


def _extract_tool_name(tool_def: dict[str, Any]) -> str:
    fn = tool_def.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"]).lower()
    if tool_def.get("name"):
        return str(tool_def["name"]).lower()
    return ""


def _conversation_uses_tools(messages: list[dict[str, Any]]) -> bool:
    """Rileva se la conversazione contiene già tool_calls o TOOL_OUTPUT."""
    for msg in messages:
        if msg.get("tool_calls") or msg.get("function_call"):
            return True
        if classify_message(msg) == TurnKind.TOOL_OUTPUT:
            return True
    return False


class CacheSafeToolTrimmer:
    """
    Riduce i token in input eliminando o restringendo gli schemi JSON dei tool in modo
    prefix-cache safe:
    - Su turni brevi/iniziali puramente Q&A senza tool attivi -> può rimuovere i tool (`NONE`).
    - Su sessioni agentiche -> applica il profilo stabile della sessione (`CORE` o `FULL`)
      evitando di cambiare gli schemi tool a metà conversazione e invalidare la KV cache.
    """

    def resolve_effective_profile(
        self,
        requested_profile: ToolProfile,
        locked_profile: ToolProfile | None,
        messages: list[dict[str, Any]],
        cfg: ToolTrimmingConfig,
    ) -> ToolProfile:
        if not cfg.enabled:
            return ToolProfile.FULL

        # Se la conversazione usa già tool, non rimuoverli mai completamente
        if requested_profile == ToolProfile.NONE and _conversation_uses_tools(messages):
            requested_profile = ToolProfile.CORE

        # Drop completo ammesso solo su turni brevi/iniziali (no invalidazione cache in sessioni lunghe)
        if requested_profile == ToolProfile.NONE and len(messages) > cfg.allow_drop_on_short_turns:
            requested_profile = ToolProfile.CORE

        if cfg.cache_safe_session_lock and locked_profile is not None:
            # Una volta bloccato CORE o FULL nella sessione, non scendere mai a NONE;
            # permetti upgrade a FULL solo se la richiesta esige espressamente FULL.
            if locked_profile == ToolProfile.FULL:
                return ToolProfile.FULL
            if locked_profile == ToolProfile.CORE and requested_profile == ToolProfile.NONE:
                return ToolProfile.CORE
            return locked_profile

        return requested_profile

    def apply(
        self,
        tools: list[dict[str, Any]] | None,
        profile: ToolProfile,
        cfg: ToolTrimmingConfig,
    ) -> tuple[list[dict[str, Any]] | None, int]:
        """Restituisce (tools_filtrati, token_risparmiati)."""
        if not cfg.enabled or not tools or profile == ToolProfile.FULL:
            return tools, 0

        original_tokens = estimate_tools_tokens(tools)

        if profile == ToolProfile.NONE:
            return None, original_tokens

        # Profilo CORE: mantiene solo i tool essenziali per coding/agentica
        core_set = {name.lower() for name in cfg.core_tools}
        filtered = [t for t in tools if _extract_tool_name(t) in core_set]

        # Se nessuno schema corrisponde ai nomi core noti, mantieni i tool originali per sicurezza
        if not filtered or len(filtered) == len(tools):
            return tools, 0

        new_tokens = estimate_tools_tokens(filtered)
        return filtered, max(0, original_tokens - new_tokens)
