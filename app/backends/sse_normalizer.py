from __future__ import annotations

import codecs
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_INLINE_LOOKAHEAD_MAX = 96
_CloseVerdict = Literal["real", "literal", "need_more"]


def strip_leading_think_blocks(
    text: str,
    *,
    preserve_horizontal_indent: bool = False,
    implicit_open_think: bool = False,
) -> str:
    """Rimuove blocchi <think>...</think> (o </think> orfani) iniziali preservando codice e tag letterali."""
    if not text:
        return text
    if not implicit_open_think and "<think" not in text.lower() and "</think" not in text.lower():
        return text
    flt = ThinkTextFilter(
        preserve_horizontal_indent=preserve_horizontal_indent,
        implicit_open_think=implicit_open_think,
    )
    return flt.feed(text) + flt.flush()


def strip_think_tags_text(text: str, *, implicit_open_think: bool = False) -> str:
    """Rimuove eventuali blocchi <think>...</think> iniziali spuri quando il thinking è disabilitato."""
    return strip_leading_think_blocks(
        text,
        preserve_horizontal_indent=False,
        implicit_open_think=implicit_open_think,
    )


def strip_think_from_json_body(body: dict[str, Any], *, implicit_open_think: bool = False) -> dict[str, Any]:
    """Ripulisce reasoning_content/reasoning e blocchi <think> da una risposta non-streaming."""
    choices = body.get("choices")
    if not isinstance(choices, list):
        return body
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        msg.pop("reasoning_content", None)
        msg.pop("reasoning", None)
        if isinstance(msg.get("content"), str):
            msg["content"] = strip_think_tags_text(msg["content"], implicit_open_think=implicit_open_think)
    return body


def _find_partial_close_start(data: str, start: int) -> int:
    tail_start = max(start, len(data) - (len(_CLOSE_TAG) - 1))
    for pos in range(tail_start, len(data)):
        if _CLOSE_TAG.startswith(data[pos:].lower()):
            return pos
    return -1


def _first_non_ws_index(data: str, start: int) -> int:
    pos = start
    end = len(data)
    while pos < end and data[pos].isspace():
        pos += 1
    return pos


class ThinkTextFilter:
    """Automa di Mealy O(1)-space context-aware per lo strip di blocchi <think> su stream arbitrariamente frammentati."""

    def __init__(
        self,
        *,
        preserve_horizontal_indent: bool = False,
        implicit_open_think: bool = False,
    ) -> None:
        self._preserve_indent = preserve_horizontal_indent
        self._in_think = implicit_open_think
        self._buf = ""
        self._trim_leading_ws = False
        self._seen_visible = False
        self._think_bt_odd = False
        self._think_tail2 = ""

    def _enter_think(self) -> None:
        self._in_think = True
        self._trim_leading_ws = False
        self._think_bt_odd = False
        self._think_tail2 = ""

    def _exit_think(self) -> None:
        self._in_think = False
        self._trim_leading_ws = True
        self._think_bt_odd = False
        self._think_tail2 = ""

    def _advance_think_state(self, segment: str) -> None:
        if not segment:
            return
        nl = segment.rfind("\n")
        if nl != -1:
            self._think_bt_odd = (segment.count("`", nl + 1) % 2) == 1
        elif (segment.count("`") % 2) == 1:
            self._think_bt_odd = not self._think_bt_odd
        self._think_tail2 = (self._think_tail2 + segment)[-2:]

    def _classify_close_at(self, data: str, idx: int, *, is_final: bool) -> _CloseVerdict:
        after = data[idx + len(_CLOSE_TAG) :]
        if self._think_tail2 in ('\\"', "\\'"):
            if len(after) < 2:
                return "real" if is_final else "need_more"
            if after[:2] == self._think_tail2:
                return "literal"
        prev1 = self._think_tail2[-1:]
        if prev1 in ('"', "'"):
            if not after:
                return "real" if is_final else "need_more"
            if after[0] == prev1:
                return "literal"
        if not self._think_bt_odd:
            return "real"
        bt_pos = after.find("`", 0, _INLINE_LOOKAHEAD_MAX)
        nl_pos = after.find("\n", 0, _INLINE_LOOKAHEAD_MAX)
        if bt_pos != -1 and (nl_pos == -1 or bt_pos < nl_pos):
            return "literal"
        if nl_pos != -1 or len(after) >= _INLINE_LOOKAHEAD_MAX or is_final:
            return "real"
        return "need_more"

    def _trim_post_think(self, data: str, start: int) -> int:
        pos = start
        end = len(data)
        if self._preserve_indent:
            while pos < end and data[pos] in ("\r", "\n"):
                pos += 1
        else:
            while pos < end and data[pos].isspace():
                pos += 1
        if pos < end:
            self._trim_leading_ws = False
        return pos

    def _emit_visible(self, chunk: str, out: list[str]) -> None:
        if not chunk:
            return
        if chunk.strip():
            self._seen_visible = True
        out.append(chunk)

    def _step_outside_think(self, data: str, i: int, out: list[str], *, is_final: bool) -> int:
        if self._trim_leading_ws:
            i = self._trim_post_think(data, i)
            if i >= len(data):
                return len(data)
        if self._seen_visible:
            self._emit_visible(data[i:], out)
            return len(data)
        non_ws = _first_non_ws_index(data, i)
        if non_ws >= len(data):
            if is_final:
                self._emit_visible(data[i:], out)
            else:
                self._buf = data[i:]
            return len(data)
        tail_low = data[non_ws:].lower()
        if tail_low.startswith(_OPEN_TAG):
            self._enter_think()
            return non_ws + len(_OPEN_TAG)
        if tail_low.startswith(_CLOSE_TAG):
            self._exit_think()
            return non_ws + len(_CLOSE_TAG)
        if not is_final and (_OPEN_TAG.startswith(tail_low) or _CLOSE_TAG.startswith(tail_low)):
            self._buf = data[i:]
            return len(data)
        self._emit_visible(data[i:], out)
        return len(data)

    def _step_inside_think(self, data: str, i: int, *, is_final: bool) -> int:
        idx = data.lower().find(_CLOSE_TAG, i)
        if idx == -1:
            hold_at = -1 if is_final else _find_partial_close_start(data, i)
            if hold_at != -1:
                self._advance_think_state(data[i:hold_at])
                self._buf = data[hold_at:]
            else:
                self._advance_think_state(data[i:])
            return len(data)
        self._advance_think_state(data[i:idx])
        verdict = self._classify_close_at(data, idx, is_final=is_final)
        if verdict == "need_more":
            self._buf = data[idx:]
            return len(data)
        end_tag = idx + len(_CLOSE_TAG)
        if verdict == "literal":
            self._advance_think_state(data[idx:end_tag])
            return end_tag
        self._exit_think()
        return end_tag

    def _drain(self, incoming: str, *, is_final: bool) -> str:
        data = self._buf + incoming
        self._buf = ""
        if not data:
            return ""
        out: list[str] = []
        i = 0
        while i < len(data):
            if self._in_think:
                i = self._step_inside_think(data, i, is_final=is_final)
            else:
                i = self._step_outside_think(data, i, out, is_final=is_final)
        return "".join(out)

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if self._seen_visible and not self._in_think and not self._buf and not self._trim_leading_ws:
            return text
        return self._drain(text, is_final=False)

    def flush(self) -> str:
        if not self._buf:
            return ""
        return self._drain("", is_final=True)


class ThinkSSEFilter:
    """Normalizzatore SSE incrementale UTF-8 che rimuove <think> e reasoning_content preservando tool_calls/timings."""

    def __init__(self, *, implicit_open_think: bool = False) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._line_buf = ""
        self._text_filter = ThinkTextFilter(implicit_open_think=implicit_open_think)
        self._last_template: dict[str, Any] | None = None

    def _build_flush_frame(self) -> str:
        rem = self._text_filter.flush()
        if not rem or self._last_template is None:
            return ""
        flush_obj = {
            "id": self._last_template.get("id", "flush"),
            "object": self._last_template.get("object", "chat.completion.chunk"),
            "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
        }
        return f"data: {json.dumps(flush_obj, ensure_ascii=False)}\n\n"

    @staticmethod
    def _line_ending(line: str) -> str:
        if line.endswith("\r\n"):
            return "\r\n"
        if line.endswith("\n"):
            return "\n"
        if line.endswith("\r"):
            return "\r"
        return ""

    def _sanitize_choice_delta(self, obj: dict[str, Any], choice0: dict[str, Any], delta: dict[str, Any]) -> bool:
        self._last_template = obj
        changed = ("reasoning_content" in delta) or ("reasoning" in delta)
        delta.pop("reasoning_content", None)
        delta.pop("reasoning", None)
        content = delta.get("content")
        if isinstance(content, str):
            cleaned = self._text_filter.feed(content)
            if cleaned != content:
                delta["content"] = cleaned
                changed = True
        if choice0.get("finish_reason") is not None:
            flushed = self._text_filter.flush()
            if flushed:
                delta["content"] = f"{delta.get('content') or ''}{flushed}"
                changed = True
        return changed

    def _process_line(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return line
        payload_str = stripped[5:].strip()
        if not payload_str:
            return line
        if payload_str == "[DONE]":
            return self._build_flush_frame() + line
        try:
            obj = json.loads(payload_str)
        except Exception:
            return line
        if not isinstance(obj, dict):
            return line
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return line
        choice0 = choices[0]
        delta = choice0.get("delta")
        if not isinstance(delta, dict):
            return line
        if not self._sanitize_choice_delta(obj, choice0, delta):
            return line
        is_empty_intermediate = (
            delta.get("content") in (None, "")
            and not delta.get("role")
            and not delta.get("tool_calls")
            and choice0.get("finish_reason") is None
            and "timings" not in obj
            and "usage" not in obj
        )
        if is_empty_intermediate:
            return None
        return f"data: {json.dumps(obj, ensure_ascii=False)}{self._line_ending(line)}"

    def process_chunk(self, raw_chunk: bytes) -> bytes:
        text = self._line_buf + self._decoder.decode(raw_chunk, final=False)
        lines = text.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            self._line_buf = lines.pop()
        else:
            self._line_buf = ""
        out_parts = [p for line in lines if (p := self._process_line(line)) is not None]
        return "".join(out_parts).encode("utf-8")

    def finalize(self) -> bytes:
        out_parts: list[str] = []
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._line_buf += tail
        if self._line_buf:
            processed = self._process_line(self._line_buf)
            self._line_buf = ""
            if processed is not None:
                out_parts.append(processed)
        flush_frame = self._build_flush_frame()
        if flush_frame:
            out_parts.append(flush_frame)
        return "".join(out_parts).encode("utf-8")


def _num_int(val: Any) -> int | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    return None


def _num_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def extract_llama_timings(data: dict[str, Any]) -> tuple[int | None, int | None, float | None]:
    """Estrae prompt_n, cache_n e predicted_per_second dai timings (o fallback usage)."""
    timings = data.get("timings")
    prompt_n: int | None = None
    cache_n: int | None = None
    decode_tps: float | None = None

    if isinstance(timings, dict):
        prompt_n = _num_int(timings.get("prompt_n"))
        cache_n = _num_int(timings.get("cache_n"))
        raw_tps = _num_float(timings.get("predicted_per_second"))
        if raw_tps is not None:
            decode_tps = round(raw_tps, 2)
        else:
            pred_n = _num_int(timings.get("predicted_n"))
            decode_ms = _num_float(timings.get("decode_ms"))
            if pred_n is not None and decode_ms and decode_ms > 0:
                decode_tps = round(pred_n / (decode_ms / 1000.0), 2)

    usage = data.get("usage")
    if isinstance(usage, dict) and prompt_n is None and cache_n is None:
        total_prompt = _num_int(usage.get("prompt_tokens"))
        p_details = usage.get("prompt_tokens_details")
        cached = _num_int(p_details.get("cached_tokens")) if isinstance(p_details, dict) else None
        if total_prompt is not None:
            cache_n = cached or 0
            prompt_n = max(0, total_prompt - cache_n)

    return prompt_n, cache_n, decode_tps


def extract_predicted_tokens(data: dict[str, Any]) -> int | None:
    timings = data.get("timings")
    if isinstance(timings, dict):
        pred = _num_int(timings.get("predicted_n"))
        if pred is not None:
            return pred
    usage = data.get("usage")
    if isinstance(usage, dict):
        return _num_int(usage.get("completion_tokens"))
    return None


def extract_usage_tokens(obj: dict[str, Any]) -> tuple[int | None, int | None]:
    """Estrae (reasoning_tokens, completion_tokens) dal blocco usage OpenAI."""
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None
    comp_n = _num_int(usage.get("completion_tokens"))
    details = usage.get("completion_tokens_details")
    reason_n = _num_int(details.get("reasoning_tokens")) if isinstance(details, dict) else None
    return reason_n, comp_n


def resolve_token_counts(
    reason_n: int | None,
    comp_n: int | None,
    reasoning_chars: int,
    content_chars: int,
    had_tool_calls: bool,
) -> tuple[int | None, int | None]:
    if reason_n is not None:
        output = (
            max(0, comp_n - reason_n)
            if comp_n is not None
            else (math.ceil(content_chars / 3.6) if content_chars > 0 else 0)
        )
        return reason_n, output

    thinking = (
        math.ceil(reasoning_chars / 3.6)
        if reasoning_chars > 0
        else (0 if (comp_n is not None or content_chars > 0) else None)
    )
    if content_chars > 0:
        output = math.ceil(content_chars / 3.6)
    elif comp_n is not None and reasoning_chars == 0:
        output = comp_n
    else:
        output = 0 if had_tool_calls else None
    return thinking, output


def _is_valid_json_args(raw_args: Any) -> bool:
    if raw_args is None or raw_args == "":
        return True
    if isinstance(raw_args, dict):
        return True
    if not isinstance(raw_args, str):
        return False
    try:
        json.loads(raw_args)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class CompletionDiagnostics:
    thinking_tokens: int | None
    output_tokens: int | None
    had_tool_calls: bool
    finish_reason: str | None
    empty_content_on_length: bool
    truncated_tool_call: bool


def _inspect_message_tools(msg: dict[str, Any]) -> tuple[bool, bool]:
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        bad = any(
            isinstance(tc, dict)
            and isinstance(tc.get("function"), dict)
            and not _is_valid_json_args(tc["function"].get("arguments"))
            for tc in tool_calls
        )
        return True, bad
    return bool(msg.get("function_call")), False


def extract_completion_diagnostics(body: dict[str, Any]) -> CompletionDiagnostics:
    """Estrae metriche token, finish_reason e anomalie di troncamento da risposta non-streaming."""
    had_tool_calls = False
    truncated_tool_call = False
    reasoning_chars = 0
    content_chars = 0
    visible_chars = 0
    finish_reason: str | None = None

    for ch in body.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        if ch.get("finish_reason") is not None:
            finish_reason = str(ch["finish_reason"])
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        msg_tools, msg_bad_json = _inspect_message_tools(msg)
        had_tool_calls = had_tool_calls or msg_tools
        truncated_tool_call = truncated_tool_call or msg_bad_json
        r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
        c_txt = msg.get("content") or ""
        reasoning_chars += len(r_txt) if isinstance(r_txt, str) else 0
        if isinstance(c_txt, str):
            content_chars += len(c_txt)
            visible_chars += len(strip_think_tags_text(c_txt).strip())

    truncated_tool_call = truncated_tool_call or (finish_reason == "length" and had_tool_calls)
    empty_on_length = finish_reason == "length" and visible_chars == 0 and not had_tool_calls
    reason_n, comp_n = extract_usage_tokens(body)
    thinking, output = resolve_token_counts(reason_n, comp_n, reasoning_chars, content_chars, had_tool_calls)
    return CompletionDiagnostics(
        thinking_tokens=thinking, output_tokens=output, had_tool_calls=had_tool_calls,
        finish_reason=finish_reason, empty_content_on_length=empty_on_length, truncated_tool_call=truncated_tool_call,
    )


class StreamMetricsAccumulator:
    """Raccoglie metriche thinking/output/tool_calls/timings/finish_reason da uno stream SSE."""

    _MAX_BUF_CHARS = 262144

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        self._buf = ""
        self._discard_until_newline = False
        self._visible_filter = ThinkTextFilter()
        self.prompt_n: int | None = None
        self.cache_n: int | None = None
        self.predicted_n: int | None = None
        self.decode_tps: float | None = None
        self.finish_reason: str | None = None
        self._usage_reasoning: int | None = None
        self._usage_completion: int | None = None
        self._reasoning_chars = 0
        self._content_chars = 0
        self._visible_chars = 0
        self._tool_args_by_idx: dict[int, list[str]] = {}
        self.had_tool_calls = False
        self._first_token_ts: float | None = None
        self._last_token_ts: float | None = None

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        decoded = self._decoder.decode(chunk, final=False)
        if self._discard_until_newline:
            nl = decoded.find("\n")
            if nl == -1:
                return
            decoded = decoded[nl + 1 :]
            self._discard_until_newline = False
            if not decoded:
                return
        self._buf += decoded
        lines = self._buf.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            tail = lines.pop()
            if len(tail) > self._MAX_BUF_CHARS:
                self._buf = ""
                self._discard_until_newline = True
            else:
                self._buf = tail
        else:
            self._buf = ""
        for line in lines:
            self._process_line(line)

    def _record_tool_delta(self, tool_calls: Any) -> None:
        if not isinstance(tool_calls, list):
            return
        for pos, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            idx = tc.get("index")
            key = int(idx) if isinstance(idx, int) else pos
            bucket = self._tool_args_by_idx.setdefault(key, [])
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                bucket.append(fn["arguments"])

    def _consume_choice(self, ch: dict[str, Any]) -> None:
        if ch.get("finish_reason") is not None:
            self.finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            return
        now = time.perf_counter()
        if delta.get("tool_calls") or delta.get("function_call"):
            self.had_tool_calls = True
            self._record_tool_delta(delta.get("tool_calls"))
            self._first_token_ts = self._first_token_ts or now
            self._last_token_ts = now
        r_txt = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(r_txt, str) and r_txt:
            self._reasoning_chars += len(r_txt)
            self._first_token_ts = self._first_token_ts or now
            self._last_token_ts = now
        c_txt = delta.get("content")
        if isinstance(c_txt, str) and c_txt:
            self._content_chars += len(c_txt)
            self._visible_chars += len(self._visible_filter.feed(c_txt).strip())
            self._first_token_ts = self._first_token_ts or now
            self._last_token_ts = now

    def _process_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return
        payload_str = stripped[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            obj = json.loads(payload_str)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        p_n, c_n, tps = extract_llama_timings(obj)
        if p_n is not None:
            self.prompt_n = p_n
        if c_n is not None:
            self.cache_n = c_n
        if tps is not None:
            self.decode_tps = tps
        pred_n = extract_predicted_tokens(obj)
        if pred_n is not None:
            self.predicted_n = pred_n
        r_tok, comp_tok = extract_usage_tokens(obj)
        if r_tok is not None:
            self._usage_reasoning = r_tok
        if comp_tok is not None:
            self._usage_completion = comp_tok
        for ch in obj.get("choices") or []:
            if isinstance(ch, dict):
                self._consume_choice(ch)

    @property
    def truncated_tool_call(self) -> bool:
        if not self.had_tool_calls:
            return False
        if self.finish_reason == "length":
            return True
        for parts in self._tool_args_by_idx.values():
            raw = "".join(parts).strip()
            if raw and not _is_valid_json_args(raw):
                return True
        return False

    @property
    def empty_content_on_length(self) -> bool:
        return self.finish_reason == "length" and self._visible_chars == 0 and not self.had_tool_calls

    def finalize(self) -> tuple[int | None, int | None, float | None, int | None, int | None, bool]:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf:
            self._process_line(self._buf)
            self._buf = ""
        self._visible_chars += len(self._visible_filter.flush().strip())
        thinking, output = resolve_token_counts(
            self._usage_reasoning,
            self._usage_completion,
            self._reasoning_chars,
            self._content_chars,
            self.had_tool_calls,
        )
        if self.decode_tps is None and self._first_token_ts is not None and self._last_token_ts is not None:
            gen_s = self._last_token_ts - self._first_token_ts
            total_gen = self.predicted_n or ((thinking or 0) + (output or 0))
            if gen_s > 0.05 and total_gen > 0:
                self.decode_tps = round(total_gen / gen_s, 2)
        return (
            self.prompt_n,
            self.cache_n,
            self.decode_tps,
            thinking,
            output,
            self.had_tool_calls,
        )
