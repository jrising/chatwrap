from __future__ import annotations

import ipaddress
import random
import socket
import time
import uuid
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from ..types import Artifact, PlannerContext, Provenance, ToolInvocation, ToolResult

_MAX_REDIRECTS = 5
_MAX_BYTES = 2_000_000
_ALLOWED_PORTS = {80, 443}
_RETRYABLE = {408, 425, 429, 500, 502, 503, 504}

_HEADERS = {
    "User-Agent": "ArachneResearch/1.0 (+https://example.invalid/research-agent)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,"
              "text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Cache-Control": "no-cache",
}


def _validate_public_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("url must be an absolute http(s) URL")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed")
    if parsed.port not in (None, *_ALLOWED_PORTS):
        raise ValueError("Only ports 80 and 443 are allowed")

    # Resolve before every request/redirect and reject SSRF destinations.
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    for _, _, _, _, sockaddr in addresses:
        if not ipaddress.ip_address(sockaddr[0]).is_global:
            raise ValueError("URL resolves to a non-public address")


def _error(code: str, message: str) -> ToolResult:
    return ToolResult(metadata={"ok": False, "error_code": code, "error": message})


def fetch_url(invocation: ToolInvocation) -> ToolResult:
    url = invocation.arguments.get("url")
    if not isinstance(url, str):
        return _error("invalid_arguments", "'url' must be a string")

    timeout_s = min(float(invocation.config.get("timeout_s", 20)), 45.0)
    max_bytes = min(int(invocation.config.get("max_bytes", _MAX_BYTES)), _MAX_BYTES)
    attempts = min(int(invocation.config.get("attempts", 3)), 4)

    try:
        current_url = url
        with httpx.Client(
            headers=_HEADERS,
            timeout=httpx.Timeout(timeout_s),
            follow_redirects=False,
            trust_env=False,  # Do not inherit proxy configuration.
        ) as client:
            for _redirect in range(_MAX_REDIRECTS + 1):
                _validate_public_url(current_url)

                response = None
                for attempt in range(attempts):
                    response = client.get(current_url)
                    if response.status_code not in _RETRYABLE or attempt + 1 == attempts:
                        break
                    retry_after = response.headers.get("Retry-After")
                    delay = min(float(retry_after or 0), 15.0) if retry_after else (
                        0.5 * (2 ** attempt) + random.uniform(0, 0.25)
                    )
                    time.sleep(delay)

                assert response is not None
                if response.is_redirect:
                    location = response.headers.get("Location")
                    if not location:
                        return _error("bad_redirect", "Redirect had no Location header")
                    current_url = urljoin(str(response.url), location)
                    continue

                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > max_bytes:
                        return _error("body_too_large", f"Response exceeds {max_bytes} bytes")

                content_type = response.headers.get("content-type", "")
                text = body.decode(response.encoding or "utf-8", errors="replace")
                now = time.time()
                provenance = Provenance(
                    source_kind="external",
                    source_id=str(response.url),
                    retrieved_at=now,
                    trust_level="untrusted",
                )
                artifact = Artifact(
                    id=str(uuid.uuid4()),
                    conversation_id=invocation.conversation_id,
                    kind="fetched_url",
                    content={
                        "url": str(response.url),
                        "status_code": response.status_code,
                        "content_type": content_type,
                        "headers": {
                            k: v for k, v in response.headers.items()
                            if k.lower() in {"content-type", "etag", "last-modified"}
                        },
                        "text": text,
                    },
                    provenance=provenance,
                    created_at=now,
                    media_type=content_type or None,
                    uri=str(response.url),
                )
                return ToolResult(artifacts=[artifact], metadata={"ok": True})

        return _error("too_many_redirects", "Exceeded redirect limit")
    except (ValueError, httpx.HTTPError, OSError) as exc:
        return _error("fetch_failed", str(exc))


fetch_url_info: dict[str, Any] = {
    "name": "fetch_url",
    "description": "Fetch a public HTTP(S) URL and return bounded raw text.",
    "fn": fetch_url,
    "config": {"defaults": {"timeout_s": 20, "attempts": 3}},
    "metadata": {
        "javascript": {
            "name": "fetch.url",
            "arguments": {
            "url": "string"
            },
        }
    },
}
