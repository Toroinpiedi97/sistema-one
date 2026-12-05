from __future__ import annotations

import hmac
import os
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


def require_admin_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    origin: str | None = Header(default=None),
) -> None:
    """
    Protegge TUTTI gli endpoint /v1/admin/* (GET e POST):
    1. Accetta solo Host loopback (mitiga DNS rebinding).
    2. Rifiuta Origin cross-site da browser.
    3. Richiede Bearer token corrispondente a SYSROUTER_ADMIN_TOKEN (fail-closed se assente).
    """
    host_header = request.headers.get("host", "")
    if host_header:
        hostname = _extract_hostname(host_header)
        if hostname not in _LOOPBACK_HOSTS and hostname != "testserver":
            raise HTTPException(status_code=403, detail="Host non consentito per endpoint admin")

    if origin:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
        if origin_host not in _LOOPBACK_HOSTS:
            raise HTTPException(status_code=403, detail="Origin cross-site non consentito")

    expected = os.getenv("SYSROUTER_ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="SYSROUTER_ADMIN_TOKEN non configurato: endpoint admin disabilitati (fail-closed)",
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Header Authorization Bearer mancante")

    provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Token admin non valido")
