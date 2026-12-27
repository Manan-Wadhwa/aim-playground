"""Remote GPU servers: a model served by an OpenAI-compatible server on another machine.

The model runs where the GPU is (``vllm serve <model>``, or SGLang, llama.cpp's server, Ollama),
and this machine only sends requests. Inspect calls it through its OpenAI-compatible provider
under a service name that starts with ``remote``::

    openai-api/remote/<served model name>          REMOTE_BASE_URL, REMOTE_API_KEY
    openai-api/remote-colab/<served model name>    REMOTE_COLAB_BASE_URL, REMOTE_COLAB_API_KEY

The service name is how the rest of AIM Playground knows the server is one you host: such a model
has no API bill (it is treated like a local ``hf/`` model by the cost rules), and each service has
its own address and key, so two servers can play two roles of one group run.

This module holds the naming rule, the address rules (a server that is not on this computer needs
an API key) and two small requests: list the served models, and one tiny chat request. Both go
through the client of Inspect's own provider (the `openai` package), so a test of a server uses
the path a run will use; this module opens no connection itself and never writes or logs a key.

Examples:
    >>> is_remote("openai-api/remote/Qwen/Qwen2.5-7B-Instruct"), is_remote("openai/gpt-4o")
    (True, False)
    >>> env_names("remote-colab")
    ('REMOTE_COLAB_BASE_URL', 'REMOTE_COLAB_API_KEY')
    >>> normalise_url("localhost:8000"), is_loopback("http://127.0.0.1:8000/v1")
    ('http://localhost:8000/v1', True)
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import time
from collections.abc import Mapping
from typing import Any, Final

__all__ = [
    "PLACEHOLDER_KEY",
    "PROVIDER",
    "SERVICE",
    "RemoteError",
    "check",
    "chat_once",
    "configured",
    "env_names",
    "is_loopback",
    "is_remote",
    "key_problem",
    "list_models",
    "model_id",
    "model_name",
    "normalise_url",
    "plain_http_note",
    "run_problem",
    "service_name",
    "service_of",
]

PROVIDER: Final = "openai-api"
"""Inspect's provider for OpenAI-compatible servers."""
SERVICE: Final = "remote"
"""The service name of a remote GPU server; a second server is ``remote-<name>``."""
PLACEHOLDER_KEY: Final = "not-needed"
"""Sent as the key to a server on this computer that was started without one (Inspect's provider
wants some key; a server without ``--api-key`` ignores it)."""

_SERVICE: Final = r"remote(?:-[a-z0-9]+)*"
_NAME: Final = r"[A-Za-z0-9][A-Za-z0-9._:@+-]*(?:/[A-Za-z0-9._:@+-]+)*"
_BASE_URL_VAR: Final = r"(REMOTE(?:_[A-Z0-9]+)*)_BASE_URL"
_URL: Final = (
    r"(https?)://(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9._-]+)(?::(\d{1,5}))?(/[A-Za-z0-9._~%/+:-]*)?"
)


class RemoteError(Exception):
    """A remote server could not be used; the message says why in plain words (no key in it)."""


# --- names ----------------------------------------------------------------------------------


def service_of(model: str) -> str | None:
    """The remote service of `model` (``remote``, ``remote-colab``), or None if it is not one."""
    parts = model.split("/", 2)
    if len(parts) == 3 and parts[0] == PROVIDER and re.fullmatch(_SERVICE, parts[1]) and parts[2]:
        return parts[1]
    return None


def is_remote(model: str) -> bool:
    """Whether `model` is served by a remote GPU server (``openai-api/remote[-name]/...``)."""
    return service_of(model) is not None


def service_name(server: str | None = None) -> str:
    """The service for a server's short name: ``remote``, or ``remote-<name>``.

    Raises:
        ValueError: The name is not lowercase letters, digits and ``-``.
    """
    name = (server or "").strip().lower()
    if not name or name == SERVICE:
        return SERVICE
    service = name if name.startswith(f"{SERVICE}-") else f"{SERVICE}-{name}"
    if len(service) > 40 or not re.fullmatch(_SERVICE, service):
        raise ValueError("the server's short name is lowercase letters, digits and -, e.g. colab")
    return service


def model_id(name: str, server: str | None = None) -> str:
    """The Inspect model id for the model a server serves as `name`.

    Raises:
        ValueError: A name the server could not have given, or a bad server name.
    """
    name = name.strip()
    if not name or len(name) > 200 or not re.fullmatch(_NAME, name):
        raise ValueError(
            "the model name is the one the server serves, e.g. Qwen/Qwen2.5-7B-Instruct"
        )
    return f"{PROVIDER}/{service_name(server)}/{name}"


def model_name(model: str) -> str:
    """The name the server serves a remote `model` under (the id without its two prefixes)."""
    return model.split("/", 2)[2] if is_remote(model) else model


def env_names(service: str) -> tuple[str, str]:
    """The variables Inspect reads a service's address and key from: ``(base URL, API key)``."""
    stem = service.upper().replace("-", "_")
    return f"{stem}_BASE_URL", f"{stem}_API_KEY"


# --- addresses ------------------------------------------------------------------------------


def _parts(url: str) -> tuple[str, str, int | None, str] | None:
    """``(scheme, host, port, path)`` of an http(s) address without user, query or fragment."""
    found = re.fullmatch(_URL, url)
    if found is None:
        return None
    port = int(found[3]) if found[3] else None
    if port is not None and not 0 < port < 65536:
        return None
    return found[1], found[2], port, found[4] or ""


def normalise_url(text: str) -> str:
    """A server address as a base URL: ``http://`` is added, and ``/v1`` when there is no path.

    Raises:
        ValueError: Not an http(s) address, or one with a user name, a password or a query in it.
    """
    url = text.strip()
    if not url or len(url) > 500 or re.search(r"[\s\"'<>\\]", url):
        raise ValueError("give the server's address, e.g. http://localhost:8000/v1")
    if "://" not in url:
        url = f"http://{url}"
    if not url.startswith(("http://", "https://")):
        raise ValueError("the address starts with http:// or https://")
    if "@" in url:
        raise ValueError(
            "leave user names and passwords out of the address: the key goes in its own field"
        )
    if "?" in url or "#" in url:
        raise ValueError("the address ends at its path, e.g. https://example.com/v1")
    parts = _parts(url)
    if parts is None:
        raise ValueError("that is not an address; e.g. http://localhost:8000/v1")
    scheme, host, port, path = parts
    return f"{scheme}://{host}{f':{port}' if port else ''}{path.rstrip('/') or '/v1'}"


def is_loopback(url: str) -> bool:
    """Whether `url` names this computer: ``localhost`` or a loopback address (an SSH tunnel)."""
    parts = _parts(url)
    if parts is None:
        return False
    host = parts[1].strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def key_problem(url: str, has_key: bool) -> str | None:
    """Why `url` cannot be used with or without a key, or None.

    A server that is not on this computer needs a key: its address can be found by others.
    """
    if has_key or is_loopback(url):
        return None
    return (
        "this server is not on this computer, so it needs an API key: start it with one "
        "(vllm serve ... --api-key ...) and give the same key here. Without a key, anyone who "
        "finds the address can use your GPU. A server reached through an SSH tunnel "
        "(http://localhost:...) needs none."
    )


def plain_http_note(url: str) -> str | None:
    """A warning for a key sent over plain http to another machine, or None."""
    if url.startswith("http://") and not is_loopback(url):
        return (
            "This address is plain http to another machine: the key and every prompt cross the "
            "network unencrypted. Prefer an SSH tunnel or an https address."
        )
    return None


# --- requests -------------------------------------------------------------------------------


def _client(base_url: str, key: str | None, timeout: float) -> Any:
    """The OpenAI client Inspect's provider would use for a run against `base_url`.

    Raises:
        RemoteError: Inspect cannot build the provider (the `openai` package is missing).
    """
    from inspect_ai.model import get_model

    try:
        model = get_model(f"{PROVIDER}/{SERVICE}/probe", base_url=base_url,
                          api_key=key or PLACEHOLDER_KEY, memoize=False)  # fmt: skip
        client: Any = getattr(model.api, "client")  # noqa: B009 - not on the base class
        return client.with_options(timeout=timeout, max_retries=0)
    except Exception as error:
        raise RemoteError(
            "a remote server is reached through Inspect's OpenAI-compatible provider, which "
            f"could not be loaded here ({type(error).__name__}): install the openai package "
            '(pip install "aim-playground[openai]")'
        ) from None


def _problem(error: Exception, url: str, has_key: bool, timeout: float) -> str:
    """Why a request to `url` failed, in plain words (never the provider's text: no key in it)."""
    kind = type(error).__name__
    status = getattr(error, "status_code", None)
    if isinstance(error, TimeoutError) or "Timeout" in kind:
        return f"no answer from {url} within {timeout:g} seconds"
    if isinstance(status, int):
        if status in (401, 403):
            what = "refused the key" if has_key else "wants an API key"
            return (f"the server at {url} {what} (HTTP {status}): give the key it was "
                    "started with")  # fmt: skip
        if status == 404:
            return (f"{url} was not found on the server (HTTP 404): the address of an "
                    "OpenAI-compatible server usually ends in /v1, and the model name must be "
                    "one it serves")  # fmt: skip
        return f"the server at {url} answered HTTP {status}"
    if "Connection" in kind or isinstance(error, OSError):
        return f"nothing answers at {url}: is the server running, and the tunnel open?"
    return (f"{url} answered, but not as an OpenAI-compatible server ({kind}): the address "
            "usually ends in /v1")  # fmt: skip


def _ask(base_url: str, key: str | None, timeout: float, path: str, call: Any) -> Any:
    """Run one request (`call` on the client) and return the SDK's answer.

    Raises:
        RemoteError: No answer, a refusal, or an answer that is not the API's.
    """
    url = f"{base_url.rstrip('/')}/{path}"
    client = _client(base_url, key, timeout)

    async def go() -> Any:
        try:
            return await asyncio.wait_for(call(client), timeout + 1)
        finally:
            await client.close()

    try:
        return asyncio.run(go())
    except Exception as error:
        raise RemoteError(_problem(error, url, bool(key), timeout)) from None


def list_models(base_url: str, key: str | None = None, *, timeout: float = 10.0) -> list[str]:
    """The model names the server at `base_url` serves (``GET <base_url>/models``).

    Raises:
        RemoteError: The server did not answer, refused the key, or is not OpenAI-compatible.
    """
    found = _ask(base_url, key, timeout, "models", lambda client: client.models.list())
    items: Any = getattr(found, "data", None)
    if not isinstance(items, list):
        raise RemoteError(f"{base_url.rstrip('/')}/models answered, but without a list of "
                          "models: the address usually ends in /v1")  # fmt: skip
    ids = [getattr(item, "id", None) for item in items]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    return [i for i in ids if isinstance(i, str) and i]


def chat_once(
    base_url: str, model: str, key: str | None = None, *, timeout: float = 60.0
) -> dict[str, Any]:
    """Send one tiny chat request to `model` and time it.

    Returns:
        ``{"model": the name the server answered as, "latency_ms": ..., "reply": its first
        characters}``.

    Raises:
        RemoteError: No usable answer.
    """
    start = time.perf_counter()
    found = _ask(
        base_url, key, timeout, "chat/completions",
        lambda client: client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Say OK."}], max_tokens=4,
            temperature=0,
        ),
    )  # fmt: skip
    elapsed = time.perf_counter() - start
    try:
        reply = found.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError):
        raise RemoteError(
            f"{base_url.rstrip('/')}/chat/completions answered, but not with a chat completion"
        ) from None
    return {"model": str(getattr(found, "model", None) or model),
            "latency_ms": round(elapsed * 1000), "reply": str(reply)[:80]}  # fmt: skip


def check(base_url: str, key: str | None = None, *, timeout: float = 5.0) -> dict[str, Any]:
    """Whether the server at `base_url` answers, and what it serves (never raises)."""
    start = time.perf_counter()
    try:
        models = list_models(base_url, key, timeout=timeout)
    except RemoteError as error:
        return {"base_url": base_url, "reachable": False, "models": [], "latency_ms": None,
                "problem": str(error)}  # fmt: skip
    return {"base_url": base_url, "reachable": True, "models": models,
            "latency_ms": round((time.perf_counter() - start) * 1000), "problem": None}  # fmt: skip


# --- the environment of a run ---------------------------------------------------------------


def configured(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """The remote servers the environment names: one per ``REMOTE[_NAME]_BASE_URL`` variable.

    Each is ``{"service", "variable", "base_url", "key_variable", "key_present"}``; the key's
    value is never part of the result.
    """
    env = os.environ if env is None else env
    out: list[dict[str, Any]] = []
    for name in sorted(env):
        found = re.fullmatch(_BASE_URL_VAR, name)
        if not found or not env[name].strip():
            continue
        key_var = f"{found[1]}_API_KEY"
        out.append({"service": found[1].lower().replace("_", "-"), "variable": name,
                    "base_url": env[name].strip(), "key_variable": key_var,
                    "key_present": bool(env.get(key_var))})  # fmt: skip
    return out


def run_problem(
    model: str, base_url: str | None = None, env: Mapping[str, str] | None = None
) -> tuple[str | None, str | None]:
    """Whether a run of the remote `model` can start: ``(problem, note)``.

    `base_url` is the run's own (``-M base_url=...``), which goes before the service's variable.
    A problem stops the run before anything is written; a note is printed and the run goes on.
    """
    env = os.environ if env is None else env
    service = service_of(model)
    if service is None:
        return None, None
    url_var, key_var = env_names(service)
    given = (base_url or env.get(url_var) or "").strip()
    if not given:
        return (
            f"{model} is served by a remote GPU server, and its address is not set. Set "
            f"{url_var} (e.g. {url_var}=http://localhost:8000/v1) or pass -M base_url=...; in "
            "Studio, add the server in Models.",
            None,
        )
    try:
        url = normalise_url(given)
    except ValueError as error:
        return f"{url_var}: {error}.", None
    problem = key_problem(url, bool(env.get(key_var)))
    if problem is not None:
        return f"{model}: {problem} Set {key_var} to the key.", None
    return None, plain_http_note(url)
