from __future__ import annotations

import re
from abc import ABC
from functools import lru_cache
from typing import Any, Literal

from anthropic import AsyncAnthropic
from ollama import AsyncClient

from app.core.config import settings


@lru_cache(maxsize=1)
def _ollama_client(host: str) -> AsyncClient:
  return AsyncClient(host=host, timeout=180, trust_env=False)


class BaseAgent(ABC):
  """Text requests for annotation, editing and preview summaries."""

  _client: AsyncAnthropic | None = None
  model: str = "claude-sonnet-4-6"

  @classmethod
  def _get_client(cls) -> AsyncAnthropic:
    if cls._client is None:
      cls._client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    return cls._client

  async def _call(
    self,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    output_format: Literal["json"] | dict[str, Any] | None = None,
  ) -> str:
    model = settings.model_for(self.model)
    if settings.LLM_PROVIDER == "ollama":
      reply = await _ollama_client(settings.LLM_BASE_URL).chat(
        model=model,
        messages=[
          {"role": "system", "content": system},
          {"role": "user", "content": user},
        ],
        options={
          "temperature": temperature,
          "num_predict": max_tokens,
          "num_ctx": settings.OLLAMA_NUM_CTX,
        },
        think=False,
        format=output_format,
      )
      if not reply.message.content:
        raise ValueError(f"Ollama returned an empty response for {model}")
      return reply.message.content

    response = await self._get_client().messages.create(
      model=model,
      max_tokens=max_tokens,
      temperature=temperature,
      system=system,
      messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text  # type: ignore[union-attr]

  @staticmethod
  def _extract_json(text: str) -> str:
    """
    Extract the JSON string inside a fenced code block from an LLM response.
    If no fence is found, return the text as-is.
    """
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
      return match.group(1).strip()
    return text.strip()
