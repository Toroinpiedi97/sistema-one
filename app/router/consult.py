from __future__ import annotations

import copy
import logging
import time
from typing import Any

import httpx

from app.config import ConsultConfig, TierConfig
from app.router.inspector import classify_message
from app.schemas import TurnKind, estimate_message_tokens, extract_message_text

logger = logging.getLogger("sysrouter.consult")

_CONSULT_SYSTEM = """Sei un Principal Software Engineer chiamato per un consulto rapido su un bug in cui un agente locale si è incartato.
Riceverai un brief compatto con l'obiettivo, gli ultimi tentativi e l'errore esatto.
Rispondi in massimo 400 token con:
1. Causa radice probabile (1-2 frasi).
2. Fix concreto e file/simboli coinvolti.
3. Trappola da evitare nel prossimo tentativo.
Niente preamboli, niente riscrittura completa di file lunghi."""


class ArchitectConsultant:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    def build_brief(self, messages: list[dict[str, Any]], max_tokens: int) -> str:
        """Costruisce un brief deterministico entro max_tokens: obiettivo + ultime azioni + errore."""
        sections: list[str] = []
        used_tokens = 0

        # 1. Obiettivo iniziale (primo messaggio umano)
        for msg in messages:
            if classify_message(msg) == TurnKind.HUMAN_USER:
                goal = extract_message_text(msg)[:2000]
                sections.append(f"## Obiettivo iniziale\n{goal}")
                used_tokens += int(len(goal) / 3.6) + 20
                break

        # 2. Ultimi 4 turni a ritroso entro il budget residuo
        recent_blocks: list[str] = []
        budget_left = max(400, max_tokens - used_tokens)
        for msg in reversed(messages[-5:]):
            kind = classify_message(msg)
            text = extract_message_text(msg).strip()
            if not text:
                continue
            toks = estimate_message_tokens(msg)
            if toks > budget_left:
                keep_chars = max(300, int(budget_left * 3.4))
                # Conserva coda (dove stanno gli errori) e testa
                text = f"{text[: keep_chars // 3]}\n...[troncato]...\n{text[-2 * keep_chars // 3 :]}"
                toks = budget_left
            recent_blocks.append(f"### [{kind.value}]\n{text}")
            budget_left -= toks
            if budget_left <= 100:
                break

        sections.append("## Ultimi turni ed errore\n" + "\n\n".join(reversed(recent_blocks)))
        return "\n\n".join(sections)

    async def consult(
        self,
        messages: list[dict[str, Any]],
        architect_cfg: TierConfig,
        consult_cfg: ConsultConfig,
    ) -> tuple[str | None, float]:
        t0 = time.perf_counter()
        brief = self.build_brief(messages, consult_cfg.max_brief_tokens)
        url = f"{architect_cfg.base_url.rstrip('/')}/chat/completions"

        payload = {
            "model": architect_cfg.effective_model,
            "stream": False,
            "temperature": 0.1,
            "max_tokens": consult_cfg.max_advice_tokens,
            "messages": [
                {"role": "system", "content": _CONSULT_SYSTEM},
                {"role": "user", "content": brief},
            ],
        }
        headers = {
            "Authorization": f"Bearer {architect_cfg.api_key}",
            "Content-Type": "application/json",
            **architect_cfg.extra_headers,
        }

        try:
            resp = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(connect=5.0, read=consult_cfg.timeout_s, write=20.0, pool=10.0),
            )
            resp.raise_for_status()
            advice = resp.json()["choices"][0]["message"]["content"].strip()
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info("Consulto MoE completato in %.0f ms (%d char)", elapsed, len(advice))
            return advice, elapsed
        except Exception as exc:
            logger.warning("Consulto MoE fallito (%s): proseguo su worker diretto", exc)
            return None, (time.perf_counter() - t0) * 1000

    @staticmethod
    def inject_advice_into_last_turn(messages: list[dict[str, Any]], advice: str) -> list[dict[str, Any]]:
        """Inietta il consiglio solo sull'ultimo messaggio: preserva la prefix cache dei turni 0..N-1."""
        if not messages or not advice:
            return messages
        updated = copy.deepcopy(messages)
        block = (
            "\n\n<architect_consultation>\n"
            f"{advice}\n"
            "</architect_consultation>\n"
            "Applica questa diagnosi per risolvere l'errore in modo pulito."
        )
        last = updated[-1]
        content = last.get("content")
        if isinstance(content, str):
            last["content"] = content + block
        elif isinstance(content, list):
            content.append({"type": "text", "text": block})
        return updated
