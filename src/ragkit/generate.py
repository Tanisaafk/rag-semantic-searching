"""Answer generation — the "G" in RAG.

Retrieval is fully local; generation is bring-your-own-key. The
:class:`LLMClient` interface has three implementations:

* :class:`ExtractiveClient` — no model, no key, no network. Returns the single
  best retrieved passage as the answer. This keeps the whole pipeline runnable
  offline and is what the tests and the default API use.
* :class:`OpenAIClient` / :class:`AnthropicClient` — thin adapters that build a
  grounded prompt and call the respective provider. They read the API key from
  the environment and import their SDK lazily, so importing this module never
  requires either package to be installed.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

from .retriever import RetrievedPassage

_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer the user's question "
    "using ONLY the provided context passages. If the answer is not in the "
    "context, say you don't know. Be concise and do not invent facts."
)


def build_prompt(question: str, passages: list[RetrievedPassage]) -> str:
    """Assemble a grounded prompt from retrieved passages and the question."""
    context = "\n\n".join(
        f"[{i + 1}] {p.text}" for i, p in enumerate(passages)
    )
    return (
        f"Context passages:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above:"
    )


@runtime_checkable
class LLMClient(Protocol):
    """Interface for answer generators."""

    def generate(self, question: str, passages: list[RetrievedPassage]) -> str:
        """Return an answer string grounded in ``passages``."""
        ...


class ExtractiveClient:
    """Zero-dependency extractive "generator".

    Returns the highest-scoring passage's text as the answer. This is not
    abstractive generation — it is honest about being extractive — but it lets
    the full retrieve-then-answer pipeline run with no model and no key.
    """

    def generate(self, question: str, passages: list[RetrievedPassage]) -> str:
        if not passages:
            return "I don't have enough information to answer that."
        return passages[0].text


class OpenAIClient:
    """Adapter for OpenAI chat completions (bring-your-own-key).

    Reads ``OPENAI_API_KEY`` from the environment. The ``openai`` package is
    imported only when :meth:`generate` is called, so this class can be
    constructed and type-checked without the SDK installed.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model

    def generate(self, question: str, passages: list[RetrievedPassage]) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Generation is bring-your-own-key; "
                "retrieval works without it."
            )
        from openai import OpenAI  # imported lazily

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, passages)},
            ],
        )
        return response.choices[0].message.content or ""


class AnthropicClient:
    """Adapter for the Anthropic Messages API (bring-your-own-key).

    Reads ``ANTHROPIC_API_KEY`` from the environment. The ``anthropic`` package
    is imported only when :meth:`generate` is called. Defaults to Claude Opus 4.8
    (``claude-opus-4-8``).
    """

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 1024) -> None:
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, question: str, passages: list[RetrievedPassage]) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Generation is bring-your-own-key; "
                "retrieval works without it."
            )
        import anthropic  # imported lazily

        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=_SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": build_prompt(question, passages)},
            ],
        )
        return "".join(block.text for block in message.content if block.type == "text")


def build_client(backend: str) -> LLMClient:
    """Construct an :class:`LLMClient` for the named backend."""
    if backend == "extractive":
        return ExtractiveClient()
    if backend == "openai":
        return OpenAIClient()
    if backend == "anthropic":
        return AnthropicClient()
    raise ValueError(f"unknown generation backend: {backend!r}")
