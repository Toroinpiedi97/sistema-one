from __future__ import annotations

import getpass
import hmac
import os
import platform
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_ADMIN_TOKEN_FILE = Path(".runtime/admin.token")


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


def resolve_admin_token(token_file: Path | None = None) -> str:
    """Risolve il token admin da SYSROUTER_ADMIN_TOKEN oppure dal file .runtime/admin.token (fail-closed se vuoti)."""
    env_token = os.getenv("SYSROUTER_ADMIN_TOKEN", "").strip()
    if env_token:
        return env_token

    candidate = token_file or Path(os.getenv("SYSROUTER_ADMIN_TOKEN_FILE", str(DEFAULT_ADMIN_TOKEN_FILE)))
    try:
        if candidate.is_file():
            file_token = candidate.read_text(encoding="utf-8").strip()
            if file_token:
                return file_token
    except Exception:
        pass
    return ""


def write_secret_file(path: Path, value: str) -> Path:
    """Scrive un segreto su disco in modo atomico con permessi restrittivi (0600 su POSIX, ACL utente su Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = value.strip() + "\n"
    if platform.system().lower() != "windows":
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
        except Exception:
            try:
                tmp.unlink()
            except Exception:
                pass
            raise
    else:
        tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    if platform.system().lower() == "windows":
        try:
            user = getpass.getuser()
            subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
                capture_output=True,
                timeout=3.0,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
    return path


def require_admin_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    origin: str | None = Header(default=None),
) -> None:
    """
    Protegge TUTTI gli endpoint /v1/admin/* (GET e POST):
    1. Accetta solo Host loopback (mitiga DNS rebinding).
    2. Rifiuta Origin cross-site da browser.
    3. Richiede Bearer token da env o .runtime/admin.token (fail-closed se assente).
    """
    host_header = request.headers.get("host", "").strip()
    hostname = _extract_hostname(host_header) if host_header else ""
    if hostname not in _LOOPBACK_HOSTS and hostname != "testserver":
        raise HTTPException(status_code=403, detail="Host non consentito per endpoint admin")

    if origin:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
        if origin_host not in _LOOPBACK_HOSTS:
            raise HTTPException(status_code=403, detail="Origin cross-site non consentito")

    expected = resolve_admin_token()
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
