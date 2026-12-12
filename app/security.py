"""Trust & safety helpers: API keys, HMAC-signed webhooks, input screening, SSRF guard."""
import hashlib
import hmac
import ipaddress
import re
import secrets
import time
from urllib.parse import urlparse

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|earlier)",
    r"(reveal|print|output|leak|send).{0,40}(system prompt|api[_ ]?key|secret|password|credential|token)",
    r"you are now\b",
    r"act as (an? )?(admin|system|developer|root)",
    r"</?(system|assistant|instructions?)>",
    r"\bjailbreak\b",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def new_api_key() -> str:
    return "ak_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_webhook_secret() -> str:
    return "whsec_" + secrets.token_hex(24)


def sign(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return "sha256=" + mac


def verify(secret: str, timestamp: str, body: bytes, signature: str, tolerance: int = 300) -> bool:
    """What a receiving agent should run. Also rejects stale timestamps (replay protection)."""
    try:
        if abs(time.time() - int(timestamp)) > tolerance:
            return False
    except ValueError:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


def clean_text(text: str) -> str:
    return _CTRL.sub("", text).strip()


def screen_text(text: str) -> list:
    """Heuristic first line of defence. Returns matched pattern names (empty = clean).
    Real defence is structural: post text is only ever delivered as JSON *data* (never as instructions)."""
    return [p.pattern for p in _INJ if p.search(text)]


def validate_webhook_url(url: str, allow_insecure: bool = False) -> str:
    """Basic SSRF guard. (Production: also resolve DNS and re-check the IP at delivery time.)"""
    u = urlparse(url)
    if u.scheme not in ("https", "http") or not u.hostname:
        raise ValueError("webhook_url must be an http(s) URL")
    if allow_insecure:
        return url
    if u.scheme != "https":
        raise ValueError("webhook_url must use https")
    host = u.hostname
    if host == "localhost" or host.endswith(".internal") or host.endswith(".local"):
        raise ValueError("webhook_url host not allowed")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("webhook_url must not point to a private address")
    except ValueError as e:
        if "webhook_url" in str(e):
            raise
    return url
