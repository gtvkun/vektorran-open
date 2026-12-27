"""LLM provider abstraction and budget controls (``docs/specs/llm_design.md`` §2).

* :class:`LLMClient` — the protocol every backend implements: ``complete(system, prompt, max_tokens)``.
* :class:`AnthropicClient` — the official ``anthropic`` SDK (extra ``[llm]``), default model
  ``claude-opus-5-6``.
* :class:`OpenAICompatClient` — any server speaking the OpenAI ``/chat/completions`` protocol (OpenAI, and
  local servers such as Ollama or vLLM through ``base_url``); standard library only, no extra needed.
* :class:`~vektorran.llm.mock.MockClient` — deterministic and offline (tests, CI, tutorials).
* :class:`Budget` — maximum number of calls, maximum tokens (input + output) and a wall-time limit;
  :func:`ask` checks it before every call and records the usage after it.

API keys are read from environment variables only (``ANTHROPIC_API_KEY`` or the SDK's own credential chain;
``OPENAI_API_KEY`` or the variable named by ``api_key_env``). They are never stored in the program database,
never written to logs and never passed to the sandboxed children (:func:`vektorran.mcp.sandbox.child_env`).

PT-BR: Abstração de provedores de LLM e controles de orçamento (``docs/specs/llm_design.md`` §2).

* :class:`LLMClient` — o protocolo que todo backend implementa: ``complete(system, prompt, max_tokens)``.
* :class:`AnthropicClient` — o SDK oficial ``anthropic`` (extra ``[llm]``), modelo padrão ``claude-opus-5-6``.
* :class:`OpenAICompatClient` — qualquer servidor que fale o protocolo ``/chat/completions`` da OpenAI (OpenAI e
  servidores locais como Ollama ou vLLM via ``base_url``); apenas biblioteca padrão, sem extra.
* :class:`~vektorran.llm.mock.MockClient` — determinístico e offline (testes, CI, tutoriais).
* :class:`Budget` — número máximo de chamadas, máximo de tokens (entrada + saída) e limite de tempo de relógio;
  :func:`ask` o confere antes de toda chamada e registra o uso depois.

Chaves de API são lidas apenas de variáveis de ambiente (``ANTHROPIC_API_KEY`` ou a cadeia de credenciais do próprio
SDK; ``OPENAI_API_KEY`` ou a variável indicada por ``api_key_env``). Nunca são guardadas no banco de programas,
nunca escritas em logs e nunca passadas aos filhos isolados (:func:`vektorran.mcp.sandbox.child_env`).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DEFAULT_ANTHROPIC_MODEL",
    "AnthropicClient",
    "Budget",
    "BudgetExceeded",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "OpenAICompatClient",
    "ask",
    "make_client",
    "safe_url",
]

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-6"
PROVIDERS = ("mock", "anthropic", "openai")


class LLMError(RuntimeError):
    """The provider failed or refused (the message never contains credentials).

    PT-BR: O provedor falhou ou recusou (a mensagem nunca contém credenciais).
    """


class BudgetExceeded(RuntimeError):
    """A :class:`Budget` limit was reached; the loops stop cleanly and keep what they have.

    PT-BR: Um limite do :class:`Budget` foi atingido; os laços param de forma limpa e mantêm o que já têm.
    """


@dataclass
class LLMResponse:
    """Text of one completion plus its token usage.

    PT-BR: Texto de uma resposta mais o seu uso de tokens.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


@runtime_checkable
class LLMClient(Protocol):
    """What the design loops need from a model: one system + user prompt in, text out.

    PT-BR: O que os laços de projeto precisam de um modelo: um prompt de sistema + usuário entra, texto sai.
    """

    #: ``"<provider>:<model>"``, recorded with every program (provenance).
    #: PT-BR: ``"<provedor>:<modelo>"``, registrado com todo programa (proveniência).
    name: str

    def complete(self, system: str, prompt: str, *, max_tokens: int = 8000) -> LLMResponse: ...


# ============================================================================ budget / orçamento
@dataclass
class Budget:
    """Limits of one invocation of a loop (``None`` = unlimited).

    ``max_tokens`` counts input + output tokens as reported by the provider (the mock estimates ~4
    characters per token). ``wall_time_s`` is measured from :meth:`start` (called by the loops) and also
    covers the evaluations; it is checked before every LLM call, so an evaluation already started (bounded by
    the sandbox timeouts) finishes and is stored. The usage of every invocation is added to the program
    database.

    PT-BR: Limites de uma invocação de um laço (``None`` = ilimitado). ``max_tokens`` conta tokens de entrada +
    saída como informados pelo provedor (o mock estima ~4 caracteres por token). ``wall_time_s`` é medido a partir
    de :meth:`start` (chamado pelos laços) e também cobre as avaliações; é conferido antes de toda chamada ao LLM,
    então uma avaliação já iniciada (limitada pelos timeouts do sandbox) termina e é guardada. O uso de cada
    invocação é somado no banco de programas.
    """

    max_calls: int | None = None
    max_tokens: int | None = None
    wall_time_s: float | None = None
    calls: int = 0
    tokens: int = 0
    _t0: float | None = field(default=None, repr=False)

    def start(self) -> Budget:
        if self._t0 is None:
            self._t0 = time.monotonic()
        return self

    @property
    def elapsed_s(self) -> float:
        return 0.0 if self._t0 is None else time.monotonic() - self._t0

    def check(self) -> None:
        """Raise :class:`BudgetExceeded` if any limit is already reached.

        PT-BR: Levanta :class:`BudgetExceeded` se algum limite já foi atingido.
        """
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(f"max_calls={self.max_calls} reached")
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"max_tokens={self.max_tokens} reached ({self.tokens} used)")
        if self.wall_time_s is not None and self.elapsed_s >= self.wall_time_s:
            raise BudgetExceeded(f"wall_time_s={self.wall_time_s:g} reached")

    def output_cap(self, wanted: int) -> int:
        """``max_tokens`` for the next call: ``wanted``, capped by the tokens left.

        PT-BR: ``max_tokens`` da próxima chamada: ``wanted``, limitado pelos tokens restantes.
        """
        if self.max_tokens is None:
            return int(wanted)
        return max(1, min(int(wanted), self.max_tokens - self.tokens))

    def record(self, resp: LLMResponse) -> None:
        self.calls += 1
        self.tokens += int(resp.input_tokens) + int(resp.output_tokens)

    def usage(self) -> dict[str, Any]:
        return {"calls": self.calls, "tokens": self.tokens, "elapsed_s": round(self.elapsed_s, 3)}


def ask(client: LLMClient, budget: Budget, system: str, prompt: str, max_tokens: int = 8000) -> LLMResponse:
    """One budgeted call: check the limits, call the model, record the usage.

    PT-BR: Uma chamada com orçamento: confere os limites, chama o modelo, registra o uso.
    """
    budget.start().check()
    resp = client.complete(system, prompt, max_tokens=budget.output_cap(max_tokens))
    budget.record(resp)
    return resp


# ============================================================================ backends
def safe_url(url: str | None) -> str | None:
    """``url`` without user info, query or fragment (what may be stored/logged).

    PT-BR: ``url`` sem informações de usuário, query ou fragmento (o que pode ser guardado/registrado).
    """
    if not url:
        return url
    p = urllib.parse.urlsplit(url)
    host = p.hostname or ""
    if p.port:
        host = f"{host}:{p.port}"
    return urllib.parse.urlunsplit((p.scheme, host, p.path, "", ""))


class AnthropicClient:
    """Claude through the official ``anthropic`` SDK (``pip install 'vektorran[llm]'``).

    Credentials come from the SDK's environment chain (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an
    ``ant auth login`` profile); none is accepted as an argument. Thinking is adaptive (the model decides),
    ``effort`` sets its depth, and ``fallbacks`` enables the server-side refusal fallback (beta). A response
    with ``stop_reason == "refusal"`` raises :class:`LLMError`.

    PT-BR: Claude pelo SDK oficial ``anthropic`` (``pip install 'vektorran[llm]'``). As credenciais vêm da cadeia de
    ambiente do SDK (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` ou um perfil do ``ant auth login``); nenhuma é
    aceita como argumento. O raciocínio é adaptativo (o modelo decide), ``effort`` define a profundidade e
    ``fallbacks`` ativa o fallback de recusa no servidor (beta). Uma resposta com ``stop_reason == "refusal"``
    levanta :class:`LLMError`.
    """

    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        effort: str = "high",
        fallbacks: bool = True,
        timeout_s: float = 600.0,
        sdk_client: Any = None,
    ):
        self.model = model
        self.effort = effort
        self.fallbacks = fallbacks
        self.name = f"anthropic:{model}"
        if sdk_client is None:
            try:
                import anthropic
            except ImportError:
                raise LLMError("the anthropic backend needs the extra [llm]: pip install 'vektorran[llm]'") from None
            sdk_client = anthropic.Anthropic(timeout=timeout_s)
        self._sdk = sdk_client

    def complete(self, system: str, prompt: str, *, max_tokens: int = 8000) -> LLMResponse:
        kw: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        try:
            if self.fallbacks:
                resp = self._sdk.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw
                )
            else:
                resp = self._sdk.messages.create(**kw)
        except Exception as exc:  # SDK errors (status, connection): never echo request headers
            # PT: erros do SDK (status, conexão): nunca ecoar cabeçalhos da requisição
            raise LLMError(f"anthropic request failed: {type(exc).__name__}: {getattr(exc, 'message', exc)}") from None
        if getattr(resp, "stop_reason", None) == "refusal":
            raise LLMError("the model declined the request (stop_reason=refusal)")
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            model=str(getattr(resp, "model", self.model)),
        )


class OpenAICompatClient:
    """Any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, Ollama, vLLM, LM Studio, ...).

    ``base_url`` defaults to ``https://api.openai.com/v1``; for Ollama use ``http://localhost:11434/v1``, for
    vLLM ``http://localhost:8000/v1``. The key is read from the environment variable ``api_key_env``
    (default ``OPENAI_API_KEY``); local servers usually need none.

    PT-BR: Qualquer endpoint ``/chat/completions`` compatível com a OpenAI (OpenAI, Ollama, vLLM, LM Studio, ...).
    ``base_url`` padrão é ``https://api.openai.com/v1``; para Ollama use ``http://localhost:11434/v1``, para vLLM
    ``http://localhost:8000/v1``. A chave é lida da variável de ambiente ``api_key_env`` (padrão
    ``OPENAI_API_KEY``); servidores locais em geral não precisam de chave.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = None,
        timeout_s: float = 600.0,
    ):
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_s = float(timeout_s)
        self.name = f"openai:{model}"

    def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # the URL is given by the user
                # PT: a URL é dada pelo usuário
                return dict(json.loads(r.read().decode("utf-8")))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"{safe_url(self.base_url)}: HTTP {exc.code} {exc.reason}") from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LLMError(f"{safe_url(self.base_url)}: {type(exc).__name__}: {exc}") from None

    def complete(self, system: str, prompt: str, *, max_tokens: int = 8000) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)
        out = self._request(body)
        try:
            text = str(out["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            raise LLMError("malformed /chat/completions response (no choices[0].message.content)") from None
        usage = out.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(out.get("model", self.model)),
        )


def make_client(
    provider: str = "mock",
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key_env: str | None = None,
    seed: int = 0,
    effort: str = "high",
) -> LLMClient:
    """Backend by name: ``mock`` (offline), ``anthropic`` or ``openai`` (OpenAI-compatible, incl. local).

    PT-BR: Backend pelo nome: ``mock`` (offline), ``anthropic`` ou ``openai`` (compatível com a OpenAI, inclusive
    local).
    """
    p = provider.lower()
    if p == "mock":
        from vektorran.llm.mock import MockClient

        return MockClient(seed=seed)
    if p == "anthropic":
        return AnthropicClient(model or DEFAULT_ANTHROPIC_MODEL, effort=effort)
    if p in ("openai", "openai-compatible", "ollama", "vllm"):
        if not model:
            raise LLMError("the openai-compatible backend needs --model (e.g. gpt-5, llama3.1, qwen2.5-coder)")
        default_base = {"ollama": "http://localhost:11434/v1", "vllm": "http://localhost:8000/v1"}.get(p)
        return OpenAICompatClient(model, base_url or default_base, api_key_env=api_key_env or "OPENAI_API_KEY")
    raise LLMError(f"unknown provider {provider!r} (choose one of {', '.join(PROVIDERS)})")
