"""Development-only sign-in before the first recorded browser step."""

from __future__ import annotations

import asyncio
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import dotenv_values

if TYPE_CHECKING:
  from browser_use import BrowserSession

LOCAL_HOME = "http://localhost:3000/en"
LOCAL_CAMPAIGNS = f"{LOCAL_HOME}/campaigns"
LOGIN = f"{LOCAL_HOME}/login"
LOCAL_HOMES = (LOCAL_HOME, "http://localhost:3100/en")
START_PAGES = tuple(url for home in LOCAL_HOMES for url in (home, f"{home}/campaigns"))
ENV_FILE = Path(__file__).resolve().parents[4] / "currybo-webapp" / ".env.local"


async def sign_in(session: BrowserSession, *, start_url: str = LOCAL_CAMPAIGNS) -> str:
  if start_url not in START_PAGES:
    raise ValueError("Invalid local CurryBO start page")
  home = start_url.removesuffix("/campaigns")
  login = f"{home}/login"
  env = dotenv_values(ENV_FILE, interpolate=False)
  password = env.get("TEST_AUTH_PASSWORD")
  if env.get("ENABLE_TEST_AUTH") != "true" or not password:
    raise RuntimeError("Enable CurryBO's local test login in currybo-webapp/.env.local")

  username = f"uxagent{secrets.randbelow(10**12):012d}"
  await session.navigate_to(login)
  page = await session.get_current_page()
  if page is None:
    raise RuntimeError("Could not open the local login page")
  form = "#local-test-login"
  for _ in range(60):
    if await page.get_elements_by_css_selector(form):
      break
    await asyncio.sleep(0.25)
  else:
    raise RuntimeError("Missing local test login form")
  if await page.evaluate("() => location.href") != login:
    raise RuntimeError("Unexpected login origin or path")
  (user,) = await page.get_elements_by_css_selector(f"{form} input[name=username]")
  (secret,) = await page.get_elements_by_css_selector(f"{form} input[type=password]")
  (submit,) = await page.get_elements_by_css_selector(f"{form} button[type=submit]")
  await user.fill(username)
  if (
    await page.evaluate(
      "() => document.querySelector('#local-test-login input[name=username]').value"
    )
    != username
  ):
    raise RuntimeError("Could not set the isolated test account")
  await secret.fill(password)
  await submit.click()
  for _ in range(100):
    await asyncio.sleep(0.3)
    page = await session.get_current_page()
    if page is None:
      continue
    try:
      if await page.evaluate("() => location.href") != f"{home}/campaigns":
        continue
      # Use the app's session identity, independent of campaign UI and locale.
      email = await page.evaluate(
        """() => fetch('/api/auth/session', {mode: 'same-origin', redirect: 'error'})
          .then(response => response.json())
          .then(session => session?.user?.email || '')"""
      )
    except RuntimeError:
      # The browser can replace its JS execution context during the redirect.
      continue
    if email == f"{username}@test.local":
      # CurryBO always redirects to campaigns after development sign-in.
      # The study begins on the home page so campaign discovery is observable.
      if start_url == home:
        await session.navigate_to(home)
        page = await session.get_current_page()
        if page is None or await page.evaluate("() => location.href") != home:
          raise RuntimeError("Could not start at the local CurryBO home page")
      print(f"Signed in to local CurryBO as {username}", flush=True)
      return email
    if email:
      raise RuntimeError("Unexpected CurryBO test account")
  raise RuntimeError("Unable to verify CurryBO test sign-in")
