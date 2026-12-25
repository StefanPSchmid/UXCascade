"""Model selection and opt-in connectivity check for the experiment CLI."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel

from app.core.config import settings

if TYPE_CHECKING:
  from browser_use.llm.base import BaseChatModel

Provider = Literal[
  "ollama", "anthropic", "openai", "gemini", "openrouter", "compatible"
]

# Only used when explicitly choosing a provider via the CLI. Keep YAML replayable.
DEFAULT_MODELS: dict[Provider, str | None] = {
  "ollama": "qwen3.5:9b",
  "anthropic": "claude-sonnet-4-6",
  "openai": "gpt-5.4-mini",
  "gemini": "gemini-3.6-flash",
  "openrouter": None,
  "compatible": None,
}


def configuration_error(provider: Provider) -> str | None:
  """Check only the selected credentials. Never include secret values in output."""
  if provider == "ollama":
    return None
  name = f"{provider.upper()}_API_KEY"
  key = getattr(settings, name).strip()
  if not key or key.endswith("...") or key in {"YOUR_API_KEY", "CHANGE_ME"}:
    return f"Set {name} in backend/.env"
  if provider in ("compatible", "openai"):
    field = f"{provider.upper()}_BASE_URL"
    try:
      url = urlsplit(getattr(settings, field))
      local = url.hostname in ("localhost", "127.0.0.1", "::1")
      if (
        url.hostname
        and (url.scheme == "https" or (local and url.scheme == "http"))
        and url.username is None
        and url.password is None
        and not url.query
        and not url.fragment
        and url.port != 0
      ):
        return None
    except ValueError:
      pass
    return f"Set {field} in backend/.env to an HTTPS or loopback API URL without credentials or query parameters"
  return None


class VisionCheck(BaseModel):
  color: Literal["red", "green", "blue"]


async def check_vision(llm: BaseChatModel) -> bool:
  """Send a synthetic test fixture only, with the same SDK as a browser run."""
  from browser_use.llm.messages import (
    ContentPartImageParam,
    ContentPartTextParam,
    ImageURL,
    SystemMessage,
    UserMessage,
  )
  from PIL import Image

  png = BytesIO()
  Image.new("RGB", (128, 128), "blue").save(png, format="PNG")
  data = base64.b64encode(png.getvalue()).decode("ascii")
  request = UserMessage(
    content=[
      ContentPartTextParam(text="Identify the solid color in this image."),
      ContentPartImageParam(image_url=ImageURL(url=f"data:image/png;base64,{data}")),
    ]
  )
  # browser-use attaches the schema to the first system message in prompt mode.
  system = SystemMessage(content="Return only the requested JSON object.")
  response = await llm.ainvoke([system, request], output_format=VisionCheck)
  return response.completion.color == "blue"
