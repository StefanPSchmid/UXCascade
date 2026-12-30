import unittest
from unittest.mock import AsyncMock

from app.infrastructure.browser_adapter import _wait_for_idle


class WaitTests(unittest.IsolatedAsyncioTestCase):
  async def test_idle_and_settled(self):
    session = AsyncMock()
    page = session.get_current_page.return_value
    page.evaluate.side_effect = ["idle", "busy", "idle"]
    self.assertEqual((await _wait_for_idle(session))["status"], "idle")
    self.assertEqual((await _wait_for_idle(session))["status"], "settled")
    self.assertEqual(page.evaluate.await_count, 3)

  async def test_timeout_and_detached_page_continue(self):
    session = AsyncMock()
    page = session.get_current_page.return_value
    page.evaluate.return_value = "busy"
    self.assertEqual((await _wait_for_idle(session, 0.01))["status"], "timeout")
    page.evaluate.side_effect = RuntimeError("navigation")
    self.assertEqual((await _wait_for_idle(session))["status"], "unavailable")
