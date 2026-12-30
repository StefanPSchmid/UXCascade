"""Offline exercises of browser-use's real serializers with stubbed SDK calls."""

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from anthropic.types import Message

from app.core.config import settings
from app.infrastructure.browser_adapter import BrowserUseAdapter
from app.infrastructure.simulation_models import (
  DEFAULT_MODELS,
  check_vision,
  configuration_error,
)
from run_experiment import ROOT, main


class ApiModelTests(unittest.IsolatedAsyncioTestCase):
  def test_offline_cli(self):
    for provider, model in DEFAULT_MODELS.items():
      args = [
        "run_experiment.py",
        "--config",
        str(ROOT / "experiments/currybo-signed-in.yaml"),
        "--dry-run",
        "--provider",
        provider,
      ]
      if model is None:
        args += ["--model", "custom-vision"]
      with (
        self.subTest(provider=provider),
        patch("sys.argv", args),
        redirect_stdout(StringIO()) as out,
        patch("run_experiment.execute") as run,
      ):
        self.assertEqual(main(), 0)
        run.assert_not_called()
        self.assertIn(f"{provider}/{model or 'custom-vision'}", out.getvalue())
        self.assertIn("1 run(s), 12 steps", out.getvalue())

  def test_missing_keys_and_ambiguous_endpoint(self):
    with patch.multiple(
      settings,
      ANTHROPIC_API_KEY="sk-ant-...",
      GEMINI_API_KEY="",
      OPENAI_API_KEY="fake-private",
      COMPATIBLE_API_KEY="local",
    ):
      for url in (
        "",
        "http://remote.invalid/v1",
        "https://user:pass@remote.invalid/v1",
        "https://remote.invalid/?key=abc",
      ):
        with patch.object(settings, "COMPATIBLE_BASE_URL", url):
          self.assertIn("COMPATIBLE_BASE_URL", configuration_error("compatible") or "")
      with (
        patch("sys.argv", ["cli", "--list-providers"]),
        redirect_stdout(StringIO()) as out,
      ):
        self.assertEqual(main(), 0)
        self.assertNotIn("fake-private", out.getvalue())
        self.assertIn("Set ANTHROPIC_API_KEY", out.getvalue())
      for args in (
        ["--check-model", "--provider", "gemini"],
        ["--check-model", "--provider", "openrouter"],
        ["--check-model", "--provider", "openai", "--dry-run"],
      ):
        with (
          patch("sys.argv", ["cli", *args]),
          redirect_stderr(StringIO()),
          self.assertRaises(SystemExit),
          patch("run_experiment.check_vision", side_effect=AssertionError),
        ):
          main()

  async def test_openai_protocols(self):
    for provider in ("openai", "openrouter", "compatible"):
      key_field = f"{provider.upper()}_API_KEY"
      with (
        self.subTest(provider=provider),
        patch.object(settings, key_field, provider + "-only"),
        patch.object(settings, "COMPATIBLE_BASE_URL", "http://localhost:8001/v1"),
        patch.object(settings, "COMPATIBLE_OUTPUT_MODE", "schema"),
      ):
        model = DEFAULT_MODELS[provider] or "custom-vision"
        llm = BrowserUseAdapter._make_llm(1, provider=provider, model=model)
        self.assertEqual(getattr(llm, "api_key"), provider + "-only")
        if provider == "compatible":
          self.assertEqual(getattr(llm, "base_url"), "http://localhost:8001/v1")
        choice = SimpleNamespace(
          message=SimpleNamespace(content='{"color":"blue"}'), finish_reason="stop"
        )
        create = AsyncMock(return_value=SimpleNamespace(choices=[choice], usage=None))
        with patch.object(type(llm), "get_client") as sdk:
          sdk.return_value.chat.completions.create = create
          self.assertTrue(await check_vision(llm))
        assert create.await_args is not None
        request = create.await_args.kwargs
        self.assertEqual(request["model"], model)
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertIn("data:image/png;base64,", str(request["messages"]))
        if provider == "openai":
          self.assertNotIn("temperature", request)
          self.assertEqual(request["reasoning_effort"], "low")

  async def test_direct_mistral_reads_text_blocks_from_vision_response(self):
    with patch.multiple(
      settings,
      COMPATIBLE_BASE_URL="https://api.mistral.ai/v1/",
      COMPATIBLE_API_KEY="test-only",
      COMPATIBLE_OUTPUT_MODE="schema",
    ):
      llm = BrowserUseAdapter._make_llm(
        1, provider="compatible", model="mistral-5-flash"
      )
    with patch.dict(os.environ, MISTRAL_BASE_URL="https://wrong.invalid"):
      self.assertEqual(llm._get_base_url(), "https://api.mistral.ai/v1")
    content = [
      {"type": "thinking", "thinking": []},
      {"type": "text", "text": '{"color":"blue"}'},
    ]
    with patch.object(type(llm), "_post", new_callable=AsyncMock) as post:
      post.return_value = {"choices": [{"message": {"content": content}}]}
      self.assertTrue(await check_vision(llm))
    request = post.await_args.args[0]
    self.assertEqual(request["response_format"]["type"], "json_schema")
    self.assertEqual(request["temperature"], 1)
    self.assertIn("data:image/png;base64,", str(request["messages"]))

  async def test_checkpoint_without_native_json_schema(self):
    with patch.multiple(
      settings,
      COMPATIBLE_BASE_URL="http://localhost:8001/v1",
      COMPATIBLE_API_KEY="local",
      COMPATIBLE_OUTPUT_MODE="prompt",
    ):
      llm = BrowserUseAdapter._make_llm(
        1, provider="compatible", model="my-lab/checkpoint-1200"
      )
    choice = SimpleNamespace(
      message=SimpleNamespace(content='{"color":"blue"}'), finish_reason="stop"
    )
    create = AsyncMock(return_value=SimpleNamespace(choices=[choice], usage=None))
    with patch.object(type(llm), "get_client") as sdk:
      sdk.return_value.chat.completions.create = create
      self.assertTrue(await check_vision(llm))
    assert create.await_args is not None
    request = create.await_args.kwargs
    self.assertEqual(request["model"], "my-lab/checkpoint-1200")
    self.assertNotIn("response_format", request)
    self.assertNotIn("max_completion_tokens", request)
    self.assertNotIn("frequency_penalty", request)
    self.assertIn("color", request["messages"][0]["content"])
    self.assertIn("data:image/png;base64,", str(request["messages"]))

  async def test_anthropic_tool_and_vision(self):
    with patch.object(settings, "ANTHROPIC_API_KEY", "claude-only"):
      llm = BrowserUseAdapter._make_llm(
        1, provider="anthropic", model="claude-sonnet-4-6"
      )
    response = Message.model_validate(
      dict(
        id="msg_test",
        type="message",
        role="assistant",
        model=llm.model,
        content=[
          dict(
            type="tool_use", id="tool_1", name="VisionCheck", input={"color": "blue"}
          )
        ],
        stop_reason="tool_use",
        usage=dict(input_tokens=2, output_tokens=1),
      )
    )
    create = AsyncMock(return_value=response)
    with patch.object(type(llm), "get_client") as sdk:
      sdk.return_value.messages.create = create
      self.assertTrue(await check_vision(llm))
    assert create.await_args is not None
    self.assertIn("image/png", str(create.await_args.kwargs["messages"]))
    self.assertEqual(create.await_args.kwargs["tool_choice"]["name"], "VisionCheck")

  async def test_gemini_vision_and_wrong_answer(self):
    with patch.object(settings, "GEMINI_API_KEY", "gemini-only"):
      llm = BrowserUseAdapter._make_llm(1, provider="gemini", model="gemini-3.6-flash")
    self.assertEqual(getattr(llm, "api_key"), "gemini-only")
    response = SimpleNamespace(parsed=None, text='{"color":"red"}', usage_metadata=None)
    create = AsyncMock(return_value=response)
    with patch.object(type(llm), "get_client") as sdk:
      sdk.return_value.aio.models.generate_content = create
      self.assertFalse(await check_vision(llm))
      response.text = '{"color":"blue"}'
      self.assertTrue(await check_vision(llm))
    assert create.await_args is not None
    request = create.await_args.kwargs
    self.assertIn("image/png", str(request["contents"]))
    self.assertIn("response_schema", request["config"])
