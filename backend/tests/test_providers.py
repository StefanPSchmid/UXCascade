"""Provider selection tests. No network, real browser, or API keys needed."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from browser_use import ChatOllama
from ollama import AsyncClient

from app.agents.base import BaseAgent
from app.agents.tagging_agent import TaggingAgent
from app.core.config import settings
from app.infrastructure.browser_adapter import BrowserUseAdapter


class ProviderTests(unittest.IsolatedAsyncioTestCase):
  async def test_browser_action_schema(self):
    with (
      patch.object(settings, "LLM_PROVIDER", "ollama"),
      patch.object(AsyncClient, "chat", new_callable=AsyncMock) as chat,
    ):
      llm = BrowserUseAdapter._make_llm(1)
      assert isinstance(llm, ChatOllama)
      action = {"type": "array", "min_items": 1}
      await llm.get_client().chat(format={"properties": {"action": action}})
      request = chat.call_args.kwargs
      self.assertFalse(request["think"])
      self.assertEqual(
        request["format"]["properties"]["action"],
        {"type": "array", "minItems": 1, "maxItems": 1},
      )

  async def test_anthropic_defaults(self):
    with (
      patch.multiple(settings, LLM_PROVIDER="anthropic", LLM_MODEL=""),
      patch.object(BaseAgent, "_get_client") as get_client,
    ):
      create = AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(text='[["read"]]')])
      )
      get_client.return_value.messages.create = create
      self.assertEqual(await TaggingAgent().run(["Read help"]), [["read"]])
      self.assertEqual(create.call_args.kwargs["model"], "claude-haiku-4-5-20251001")
      self.assertEqual(BrowserUseAdapter._make_llm(1).model, "claude-sonnet-4-6")

  async def test_local_model_for_browser_and_text(self):
    with (
      patch.multiple(
        settings,
        LLM_PROVIDER="ollama",
        LLM_MODEL="test-model",
        LLM_BASE_URL="http://localhost:11333",
        ANTHROPIC_API_KEY="",
      ),
      patch("app.agents.base._ollama_client") as client,
      patch.object(
        BaseAgent, "_get_client", side_effect=AssertionError("Called Claude")
      ),
    ):
      chat = AsyncMock(
        return_value=SimpleNamespace(message=SimpleNamespace(content='[["read"]]'))
      )
      client.return_value.chat = chat
      self.assertEqual(await TaggingAgent().run(["Read help"]), [["read"]])
      client.assert_called_once_with(settings.LLM_BASE_URL)
      self.assertEqual(chat.call_args.kwargs["model"], "test-model")
      self.assertEqual(chat.call_args.kwargs["format"]["type"], "array")
      self.assertEqual(chat.call_args.kwargs["options"]["temperature"], 0)
      for temp in (0.0, 1.0):
        llm = BrowserUseAdapter._make_llm(temp)
        assert isinstance(llm, ChatOllama) and llm.ollama_options is not None
        self.assertEqual((llm.provider, llm.model), ("ollama", "test-model"))
        self.assertEqual(llm.host, settings.LLM_BASE_URL)
        self.assertEqual(llm.ollama_options["temperature"], temp)
      chat.side_effect = ConnectionError("Offline")
      with self.assertRaises(ConnectionError):
        await TaggingAgent().run(["Read help"])

  async def test_headless_flag_and_prompt_forwarding(self):
    with (
      patch.multiple(settings, LLM_PROVIDER="ollama", BROWSER_HEADLESS=False),
      patch("app.infrastructure.browser_adapter.browser_use") as browser,
    ):
      profile = browser.BrowserProfile
      agent = browser.Agent
      agent.return_value.run = AsyncMock(
        return_value=SimpleNamespace(is_successful=lambda: True)
      )
      await BrowserUseAdapter().run_simulation(
        "https://example.invalid", "task", "original prompt", 1, AsyncMock()
      )
      self.assertIs(profile.call_args.kwargs["headless"], False)
      self.assertEqual(
        agent.call_args.kwargs["override_system_message"], "original prompt"
      )
      self.assertEqual(agent.call_args.kwargs["task"], "task")
