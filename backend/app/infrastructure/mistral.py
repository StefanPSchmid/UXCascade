"""Mistral transport shared by the study browser and structured reviewers."""

import base64
import json
from pathlib import Path

from browser_use.llm.mistral.chat import ChatMistral
from browser_use.llm.mistral.schema import MistralSchemaOptimizer

from app.core.config import settings

MISTRAL_URL = "https://api.mistral.ai/v1"
FLASH = "mistral-5-flash"
# Flash controls sampling through reasoning effort and rejects temperature zero.
FLASH_TEMPERATURE = 1.0


class DirectMistral(ChatMistral):
  usage_file: Path | None = None

  def _get_base_url(self) -> str:
    # The upstream adapter otherwise gives MISTRAL_BASE_URL precedence.
    return str(self.base_url).rstrip("/")

  async def _post(self, payload: dict) -> dict:
    data = await super()._post(payload)
    if self.usage_file:
      role = (
        payload.get("response_format", {}).get("json_schema", {}).get("name", "browser")
      )
      with self.usage_file.open("a", encoding="utf-8") as stream:
        stream.write(
          json.dumps(
            {
              "role": role,
              "model": data.get("model", self.model),
              "usage": data.get("usage"),
            }
          )
          + "\n"
        )
    return data

  @classmethod
  def reviewer(cls, directory: Path):
    if (
      settings.COMPATIBLE_BASE_URL.rstrip("/") != MISTRAL_URL
      or not settings.COMPATIBLE_API_KEY
    ):
      raise ValueError(
        "Flash review requires the Mistral endpoint and COMPATIBLE_API_KEY"
      )
    client = cls(
      model=FLASH,
      api_key=settings.COMPATIBLE_API_KEY,
      base_url=MISTRAL_URL,
      timeout=300,
    )
    client.usage_file = directory / "usage.jsonl"
    return client

  async def structured(
    self,
    role: str,
    system: str,
    user: str,
    schema: dict,
    *,
    screens: dict[int, bytes] | None = None,
  ) -> str:
    parts: list[dict] = [{"type": "text", "text": user}]
    for step, data in (screens or {}).items():
      mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
      url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
      parts.extend(
        [
          {"type": "text", "text": f"Screen before action {step}"},
          {"type": "image_url", "image_url": {"url": url}},
        ]
      )
    payload = {
      "model": self.model,
      "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": parts if screens else user},
      ],
      "temperature": FLASH_TEMPERATURE,
      # Flash counts reasoning tokens against the response budget. Ranking
      # compares all candidate IDs across sessions, unlike a single review.
      "max_tokens": 32768 if role.endswith("Ranking") else 16384,
      "response_format": {
        "type": "json_schema",
        "json_schema": {
          "name": role,
          "strict": True,
          "schema": MistralSchemaOptimizer._strip_unsupported_keywords(schema),
        },
      },
    }
    response = await self._post(payload)
    choice = response["choices"][0]
    content = choice["message"]["content"]
    if isinstance(content, list):
      content = "".join(p["text"] for p in content if p.get("type") == "text")
    if (
      not isinstance(content, str)
      or not content.strip()
      or choice.get("finish_reason") == "length"
    ):
      raise ValueError("Missing or truncated Mistral review")
    return content
