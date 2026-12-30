from __future__ import annotations

import asyncio
import json
import re
import secrets
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import browser_use
from browser_use import ChatAnthropic, ChatGoogle, ChatOllama, ChatOpenAI
from browser_use.llm.base import BaseChatModel
from browser_use.llm.openrouter.chat import ChatOpenRouter
from ollama import AsyncClient

from app.agents.ports import BrowserPort, StepData
from app.core.config import settings
from app.domain.value_objects.persona import Persona
from app.infrastructure.mistral import MISTRAL_URL, DirectMistral
from app.infrastructure.storage_service import get_storage_service
from app.infrastructure.study_materials import (
  EntryMode,
  FieldChoice,
  clipboard_script,
  instructions,
  origin_for,
  pilot_instructions,
  register_material_tools,
)
from app.sites.website import WebsiteStudy

if TYPE_CHECKING:
  from browser_use.agent.views import AgentOutput
  from browser_use.browser.views import BrowserStateSummary

  from app.infrastructure.currybo_study import Study


async def _wait_for_idle(session, timeout: float = 10.0) -> dict:
  """Wait only on visible button feedback. No target, proposal or server checks."""
  clock = asyncio.get_running_loop().time
  start = clock()
  status = "idle"
  try:
    async with asyncio.timeout(timeout):
      page = await session.get_current_page()
      while (
        page
        and await page.evaluate("""() => [...document.querySelectorAll(
        'button[data-loading]:not([data-loading="false"]),button[aria-busy="true"]'
      )].some(el => {
        const box = el.getBoundingClientRect();
        return el.checkVisibility({opacityProperty: true, visibilityProperty: true})
          && box.width > 0 && box.height > 0 && box.bottom > 0 && box.top < innerHeight
          && box.right > 0 && box.left < innerWidth;
      }) ? 'busy' : 'idle'""")
        == "busy"
      ):
        status = "settled"
        await asyncio.sleep(0.2)
      if not page:
        status = "unavailable"
  except TimeoutError:
    status = "timeout"
  except Exception:
    # A navigation can detach the page. Never retry the user's action.
    status = "unavailable"
  return {"status": status, "seconds": round(clock() - start, 3)}


def study_task(task, materials, entry_mode, study):
  """Build the exact browser task for both execution and offline prompt review."""
  if materials:
    task += "\n\n" + instructions(materials, entry_mode)
  if study:
    if study.pilot_tools:
      task += "\n" + pilot_instructions(materials)
    task += study.tool_instructions
  return task


def _study_action_schema(schema: dict) -> None:
  """One action per observation, with no page-derived constraints on its arguments."""
  definitions = list(schema.get("$defs", {}).values()) + [schema]
  if not any("measure_reaction" in item.get("properties", {}) for item in definitions):
    return
  for item in definitions:
    props = item.get("properties", {})
    if "success" in props and "text" in props:
      item["required"] = list(dict.fromkeys([*item.get("required", []), "success"]))
      props["success"].pop("default", None)
    if "measure_reaction" in props:
      alternatives = []
      for name, field in props.items():
        value = next(
          (v for v in field.get("anyOf", [field]) if v.get("type") != "null"), None
        )
        if value:
          alternatives.append(
            {
              "type": "object",
              "properties": {name: value},
              "required": [name],
              "additionalProperties": False,
            }
          )
      if alternatives:
        item.clear()
        item["oneOf"] = alternatives


# Keep the normal interactive controls. The actor has no filesystem, arbitrary
# JavaScript, external search or arbitrary upload tools in this study.
STUDY_CONTROLS = {
  "scroll",
  "done",
  "click",
  "input",
  "select_dropdown",
  "dropdown_options",
  "navigate",
  "switch",
  "close",
  "go_back",
  "wait",
  "send_keys",
  "find_text",
  "search_page",
  "screenshot",
}


def _study_page(url: str, origin: str, pattern: str) -> bool:
  try:
    path = urlsplit(url).path or "/"
    return (
      not path.startswith("//")
      and origin_for(url) == origin
      and bool(re.fullmatch(pattern, path))
    )
  except ValueError:
    return False


def _guard_links(origin: str, pattern: str) -> str:
  return """(() => {
    const allowed = new RegExp(PATTERN);
    const check = e => {
      const link = e.target.closest?.('a[href]');
      if (!link) return;
      const url = new URL(link.href, location.href);
      if (url.origin !== ORIGIN || !allowed.test(url.pathname)) {
        e.preventDefault();
        e.stopImmediatePropagation();
      }
    };
    document.addEventListener('click',check,true);
    document.addEventListener('auxclick',check,true);
  })();""".replace("PATTERN", json.dumps(pattern)).replace("ORIGIN", json.dumps(origin))


def _study_navigation(tools: browser_use.Tools, origin: str, pattern: str) -> None:
  # browser-use's domain check alone would allow another service on localhost.
  nav = tools.registry.registry.actions["navigate"]
  original = nav.function

  async def within_site(*, params, **kwargs):
    if not _study_page(str(params.url), origin, pattern):
      return browser_use.ActionResult(error="Outside the study site")
    return await original(params=params, **kwargs)

  nav.function = within_site

  # The underlying browser action closes an entire tab. Preserve the action,
  # including the risk of losing an unsaved form. A last-tab close must not
  # destroy the recording context for all future actions.
  actions = tools.registry.registry.actions
  close = actions.pop("close")
  original_close = close.function

  async def close_browser_tab(*, params, browser_session, **kwargs):
    tabs = await browser_session.get_tabs()
    last = len(tabs) == 1 and tabs[0].target_id.endswith(params.tab_id)
    if last:
      await browser_session.navigate_to(origin + "/", new_tab=True)
    result = await original_close(
      params=params, browser_session=browser_session, **kwargs
    )
    if last:
      result.extracted_content = (
        result.extracted_content or ""
      ) + " Opened a fresh tab on the study home page."
      result.long_term_memory = result.extracted_content
    return result

  close.name = "close_browser_tab"
  close.description = (
    "Close an entire browser tab by its tab ID. Unsaved work in that tab may be lost."
  )
  close.function = close_browser_tab
  actions[close.name] = close

  @tools.action("Hover over a numbered element.", param_model=FieldChoice)
  async def hover(params: FieldChoice, browser_session):
    from browser_use.actor.element import Element

    node = await browser_session.get_element_by_index(params.index)
    if node is None or node.target_id != browser_session.agent_focus_target_id:
      return browser_use.ActionResult(error="Element not found")
    cdp = await browser_session.cdp_client_for_node(node)
    await Element(browser_session, node.backend_node_id, cdp.session_id).hover()
    return f"Hovered over element {params.index}"


class _ActionClient(AsyncClient):
  async def chat(self, *args, **kwargs):
    # browser-use 0.11 emits "min_items", which Ollama ignores. Each
    # UXCascade snapshot records one action, so request exactly one.
    schema = kwargs.get("format")
    if isinstance(schema, dict):
      action = schema.get("properties", {}).get("action", {})
      if action.get("type") == "array":
        action.pop("min_items", None)
        action.update(minItems=1, maxItems=1)
        _study_action_schema(schema)
    # This is a top-level Ollama flag, not an item in ollama_options.
    kwargs.setdefault("think", False)
    return await super().chat(*args, **kwargs)


class _BrowserOllama(ChatOllama):
  def get_client(self) -> AsyncClient:
    return _ActionClient(host=self.host, timeout=self.timeout, trust_env=False)


class BrowserUseAdapter(BrowserPort):
  """
  Concrete implementation of BrowserPort using the browser-use framework.

  SimulationAgent and PreviewAgent only see the BrowserPort interface, making it
  easy to swap this for another browser implementation (direct Playwright, headless mock, etc.).

  LLM settings:
    - Simulation: temperature=1.0 (for action diversity)
    - Preview single-step re-run: temperature=0.0

  Callback strategy:
    register_new_step_callback(BrowserStateSummary, AgentOutput, step_n)
      → Called before action execution. Records screenshot, reasoning, and next action.
    on_step_end(agent)
      → Called after action execution. Pairs the result with pre-action HTML and screenshot.
  """

  _SIMULATION_TEMPERATURE: float = 1.0
  _PREVIEW_TEMPERATURE: float = 0.0

  def __init__(
    self,
    *,
    simulation_llm: BaseChatModel | None = None,
    allowed_host: str | None = None,
    observation_only: bool = False,
    materials: dict[str, Path] | None = None,
    entry_mode: EntryMode = "choice",
    study: Study | WebsiteStudy | None = None,
    prepare_session: Callable[[browser_use.BrowserSession], Awaitable[str | None]]
    | None = None,
  ) -> None:
    self._simulation_llm = simulation_llm
    self._allowed_host = allowed_host
    self._observation_only = observation_only
    self._prepare_session = prepare_session
    self._study = study
    self._materials = materials or {}
    self._entry_mode = entry_mode
    if observation_only and materials:
      raise ValueError("Study inputs require interactive mode")

  @staticmethod
  def _browser_profile() -> browser_use.BrowserProfile:
    # Access the lazy browser classes only during a run. Importing the browser
    # session queries AppKit on macOS, even when only testing the LLM.
    return browser_use.BrowserProfile(
      headless=settings.BROWSER_HEADLESS,
      executable_path=settings.BROWSER_EXECUTABLE_PATH,
      user_data_dir=None,
      enable_default_extensions=False,
    )

  @staticmethod
  def _make_llm(
    temperature: float, *, provider: str | None = None, model: str | None = None
  ) -> BaseChatModel:
    provider = provider or settings.LLM_PROVIDER
    model = model or settings.model_for("claude-sonnet-4-6")
    if provider == "ollama":
      return _BrowserOllama(
        model=model,
        host=settings.LLM_BASE_URL,
        timeout=150,
        ollama_options={
          "temperature": temperature,
          "num_ctx": settings.OLLAMA_NUM_CTX,
          "num_predict": 2048,
        },
      )
    if provider == "gemini":
      return ChatGoogle(
        model=model,
        temperature=temperature,
        api_key=settings.GEMINI_API_KEY,
        vertexai=False,
      )
    if provider == "openrouter":
      return ChatOpenRouter(
        model=model, temperature=temperature, api_key=settings.OPENROUTER_API_KEY
      )
    if provider == "compatible":
      prompt_only = settings.COMPATIBLE_OUTPUT_MODE == "prompt"
      # Mistral 5 returns separate thinking and text blocks. Its native
      # browser-use adapter extracts text before validating structured actions.
      if not prompt_only and settings.COMPATIBLE_BASE_URL.rstrip("/") == MISTRAL_URL:
        return DirectMistral(
          model=model,
          temperature=temperature,
          api_key=settings.COMPATIBLE_API_KEY,
          base_url=settings.COMPATIBLE_BASE_URL,
          max_tokens=None,
          timeout=150,
        )
      return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.COMPATIBLE_API_KEY,
        base_url=settings.COMPATIBLE_BASE_URL,
        # Some checkpoint servers accept only basic Chat Completions fields.
        frequency_penalty=None,
        max_completion_tokens=None,
        add_schema_to_system_prompt=prompt_only,
        dont_force_structured_output=prompt_only,
        reasoning_models=[],
        remove_min_items_from_schema=True,
        remove_defaults_from_schema=True,
      )
    if provider == "openai":
      return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        remove_min_items_from_schema=True,
        remove_defaults_from_schema=True,
      )
    if provider != "anthropic":
      raise ValueError(f"Unknown browser provider: {provider}")
    return ChatAnthropic(
      model=model,
      temperature=temperature,
      api_key=settings.ANTHROPIC_API_KEY,
    )

  async def run_simulation(
    self,
    url: str,
    task: str,
    behavior_prompt: str,
    max_steps: int,
    on_step: Callable[[StepData], Awaitable[None]],
    run_id: str | None = None,
  ) -> bool:
    """
    Run a simulation using the browser-use Agent.

    Collects pre-action data via register_new_step_callback,
    then completes the StepData with action results in the on_step_end hook.
    """
    llm = self._simulation_llm or self._make_llm(self._SIMULATION_TEMPERATURE)

    pending: StepData | None = None
    step_count = 0
    materials = self._materials.copy()
    task = study_task(task, materials, self._entry_mode, self._study)
    study = None
    if self._study:
      if not run_id or (
        self._study.requires_login and (not self._prepare_session or not materials)
      ):
        raise ValueError("A study requires a run, login and materials")
      study = self._study.session(run_id, materials)
    prompt = json.dumps({"system": behavior_prompt, "task": task}, ensure_ascii=False)

    if study and self._study:
      (self._study.directory / f"{run_id}.prompts.json").write_text(
        prompt, encoding="utf-8"
      )

    async def _on_new_step(
      browser_state: BrowserStateSummary,
      agent_output: AgentOutput,
      step_n: int,
    ) -> None:
      nonlocal pending
      action_name, selector, value = _extract_action(agent_output)
      if study:
        study.record_target(
          step_count + 1,
          selector,
          browser_state.dom_state.selector_map,
          agent_output.next_goal,
        )
        if action_name == "done":
          done = getattr(agent_output.action[0], "done", None)
          study.context[str(step_count + 1)]["success_explicit"] = "success" in getattr(
            done, "model_fields_set", set()
          )
      html, elements = await _get_page_data(agent)
      screenshot = await get_storage_service().save_step_screenshot_async(
        browser_state.screenshot or "", elements
      )
      errors = list(browser_state.browser_errors)
      if not screenshot:
        errors.append(
          "Screenshot upload failed"
          if browser_state.screenshot
          else "No screenshot captured"
        )
      pending = StepData(
        step=step_count + 1,
        html=html,
        screenshot=screenshot,
        reasoning=agent_output.thinking
        or agent_output.evaluation_previous_goal
        or agent_output.next_goal
        or "",
        full_prompt=prompt,
        action_type=action_name,
        action_selector=selector,
        action_value=value,
        action_result="",
        errors=errors,
        tab_url=browser_state.url,
        tab_title=browser_state.title,
      )

    async def _on_step_end(agent: browser_use.Agent) -> None:
      """Record failures even when the model never returned a valid action."""
      nonlocal pending, step_count, task, prompt
      step_count += 1
      if pending is None:
        # A model timeout or malformed response bypasses the action callback.
        # Only attach evidence from this step, never a previous step's image.
        history = agent.history.history
        state = history[-1].state if len(history) == step_count else None
        image = state.get_screenshot() if state else None
        screenshot = (
          await get_storage_service().save_step_screenshot_async(image, [])
          if image
          else ""
        )
        pending = StepData(
          step=step_count,
          html="",
          screenshot=screenshot,
          tab_url=state.url if state else "",
          tab_title=state.title if state else "",
          reasoning="",
          full_prompt=prompt,
          action_type="error",
          action_selector=None,
          action_value=None,
          action_result="",
          errors=["Browser step produced no action"],
        )
      results = agent.state.last_result or []
      if results:
        if study and pending.action_type in {"click", "send_keys"}:
          receipt = await study.collect_copy(agent.browser_session, step_count)
          if receipt:
            result = results[-1]
            result.extracted_content = (
              (result.extracted_content or "") + "\n" + receipt
            ).strip()
            result.long_term_memory = result.extracted_content
        pending.action_result = results[-1].extracted_content or ""
        pending.errors.extend(r.error for r in results if r.error)
      await on_step(pending)
      if study and pending.action_type in {
        "click",
        "type",
        "input",
        "paste_material",
        "upload_material",
        "select_dropdown",
      }:
        # Give asynchronous app transitions a fixed interval before measuring
        # persisted state. This never repeats an action or checks for a target.
        await asyncio.sleep(self._study.settle_seconds if self._study else 0)
        if study.study.wait_for_idle:
          study.context.setdefault(str(step_count), {})[
            "idle_wait"
          ] = await _wait_for_idle(agent.browser_session)
      pending = None
      if study:
        update = await study.refresh(agent.browser_session, step_count)
        if update:
          agent.message_manager.add_new_task(update)
          task += "\n\n" + update
          prompt = json.dumps(
            {"system": behavior_prompt, "task": task}, ensure_ascii=False
          )

    clipboard_tabs: set[str] = set()
    clipboard_key = "ux-clipboard-" + secrets.token_hex(16)

    async def _open_target(agent: browser_use.Agent) -> None:
      if step_count == 0:
        if self._prepare_session:
          email = await self._prepare_session(agent.browser_session)
          if study:
            if not email:
              raise RuntimeError("Missing verified test login")
            study.email = email
        else:
          await agent.browser_session.navigate_to(url)
      elif study:
        current = await agent.browser_session.get_current_page_url()
        if not _study_page(current, origin_for(url), study.study.route_pattern):
          await agent.browser_session.navigate_to(url)
      if self._materials or study:
        # A new tab has a different CDP target. Keep its clipboard private too.
        target = agent.browser_session.agent_focus_target_id
        if target and target not in clipboard_tabs:
          cdp = await agent.browser_session.get_or_create_cdp_session()
          await cdp.cdp_client.send.Page.addScriptToEvaluateOnNewDocument(
            params={
              "source": (
                clipboard_script(
                  origin_for(url),
                  self._entry_mode,
                  clipboard_key,
                  history=bool(self._study and self._study.pilot_tools),
                )
                if self._materials
                else ""
              )
              + (
                _guard_links(origin_for(url), study.study.route_pattern)
                if study
                else ""
              ),
              "runImmediately": True,
            },
            session_id=cdp.session_id,
          )

          clipboard_tabs.add(target)

    profile = self._browser_profile()
    if self._allowed_host:
      profile.allowed_domains = [self._allowed_host]
    if self._materials:
      profile.permissions = []
    tools = None
    if self._observation_only or self._prepare_session or self._materials or study:
      tools = browser_use.Tools()
      allowed = {"scroll", "done"}
      if study and not self._observation_only:
        allowed.update(STUDY_CONTROLS)
      elif not self._observation_only:
        allowed.update({"click", "input", "select_dropdown", "dropdown_options"})
      for name in list(tools.registry.registry.actions):
        if name not in allowed:
          tools.exclude_action(name)
      if self._materials:
        register_material_tools(
          tools,
          materials,
          self._entry_mode,
          origin_for(url),
          pilot_tools=bool(self._study and self._study.pilot_tools),
        )
      if study and not self._observation_only:
        _study_navigation(tools, origin_for(url), study.study.route_pattern)
        study.register(tools)

    open_target = bool(
      self._allowed_host
      or self._observation_only
      or self._prepare_session
      or self._materials
    )
    agent = browser_use.Agent(
      task=task,
      llm=llm,
      browser_profile=profile,
      tools=tools,
      max_actions_per_step=1,
      max_history_items=self._study.history_items if self._study else None,
      llm_timeout=150 if llm.provider == "ollama" else None,
      directly_open_url=not open_target,
      use_judge=self._simulation_llm is None,
      override_system_message=behavior_prompt,
      register_new_step_callback=_on_new_step,
    )

    result = await agent.run(
      max_steps=max_steps,
      on_step_start=_open_target if open_target else None,
      on_step_end=_on_step_end,
    )

    return result.is_successful() is True

  async def run_single_step_with_html(
    self,
    fixed_html: str,
    prompt_history: list[dict],  # noqa: ARG002  # unused in current version (reserved for future use)
    persona: Persona,
    behavior_prompt: str,
  ) -> StepData:
    """
    Serve fixed HTML as a temporary file and re-simulate a single step.

    prompt_history is kept as an argument for future use via browser-use's
    injected_agent_state, but is not yet implemented in the current version.
    """
    llm = self._make_llm(self._PREVIEW_TEMPERATURE)

    # Write fixed HTML to a temporary file and serve via file:// URL
    with tempfile.NamedTemporaryFile(
      suffix=".html", mode="w", encoding="utf-8", delete=False
    ) as f:
      f.write(fixed_html)
      html_path = Path(f.name)

    file_url = html_path.as_uri()
    captured: dict = {}

    def _on_new_step(
      browser_state: BrowserStateSummary,
      agent_output: AgentOutput,
      step_n: int,
    ) -> None:
      if captured:  # only record the first step
        return
      action_name, action_selector, action_value = _extract_action(agent_output)
      captured.update(
        {
          "step": step_n,
          "screenshot_b64": browser_state.screenshot or "",
          "url": browser_state.url,
          "title": browser_state.title,
          "reasoning": (
            agent_output.thinking or agent_output.evaluation_previous_goal or ""
          ),
          "action_type": action_name,
          "action_selector": action_selector,
          "action_value": action_value,
          "errors": list(browser_state.browser_errors),
        }
      )

    raw_html_holder: list[str] = [""]
    action_result_holder: list[str] = [""]
    screenshot_url_holder: list[str] = [""]
    stop_flag: list[bool] = [False]

    async def _should_stop() -> bool:
      """Stop after one step has been executed."""
      if stop_flag[0]:
        return True
      stop_flag[0] = True
      return False

    async def _on_step_end(agent: browser_use.Agent) -> None:
      raw_html_holder[0], elements = await _get_page_data(agent)
      screenshot_url_holder[0] = await get_storage_service().save_step_screenshot_async(
        captured.get("screenshot_b64", ""), elements
      )
      if agent.history.history:
        latest = agent.history.history[-1]
        if latest.result and latest.result[-1].extracted_content:
          action_result_holder[0] = latest.result[-1].extracted_content

    agent = browser_use.Agent(
      task=f"Navigate to {file_url} and observe the page.",
      llm=llm,
      browser_profile=self._browser_profile(),
      llm_timeout=150 if settings.LLM_PROVIDER == "ollama" else None,
      override_system_message=behavior_prompt,
      register_new_step_callback=_on_new_step,
      register_should_stop_callback=_should_stop,
    )

    await agent.run(
      max_steps=1,
      on_step_end=_on_step_end,
    )

    # Delete temporary file
    try:
      html_path.unlink()
    except OSError:
      pass

    if not captured:
      # Fallback when capture fails
      return StepData(
        step=1,
        html=fixed_html,
        screenshot="",
        reasoning="",
        full_prompt="",
        action_type="navigate",
        action_selector=None,
        action_value=file_url,
        action_result="preview simulation failed",
        errors=["No step data captured"],
      )

    return StepData(
      step=captured["step"],
      html=raw_html_holder[0] or fixed_html,
      screenshot=screenshot_url_holder[0],
      reasoning=captured["reasoning"],
      full_prompt="",
      action_type=captured["action_type"],
      action_selector=captured["action_selector"],
      action_value=captured["action_value"],
      action_result=action_result_holder[0],
      errors=captured["errors"],
      tab_url=captured["url"],
      tab_title=captured["title"],
    )


# ─────────────── Helper functions ───────────────────────────────────────────


def _extract_action(
  agent_output: AgentOutput,
) -> tuple[str, str | None, str | None]:
  """
  Extract action name, selector, and value from AgentOutput.action[0].

  ActionModel is dynamically generated, so it is converted to a dict via model_dump().
  Examples:
    {"click": {"index": 5}} → ("click", None, None)
    {"input_text": {"index": 2, "text": "hello"}} → ("type", None, "hello")
    {"go_to_url": {"url": "https://..."}} → ("navigate", None, "https://...")
  """
  if not agent_output.action:
    return ("navigate", None, None)

  action_dict = agent_output.action[0].model_dump(exclude_none=True, mode="json")
  if not action_dict:
    return ("navigate", None, None)

  action_name = next(iter(action_dict.keys()))
  params: dict = action_dict.get(action_name) or {}

  selector: str | None = None
  value: str | None = None

  if "index" in params:
    selector = f"[data-index='{params['index']}']"
  if "text" in params:
    value = str(params["text"])
  elif "url" in params:
    value = str(params["url"])
  elif "query" in params:
    value = str(params["query"])
  elif "value" in params:
    value = str(params["value"])
  elif params:
    value = json.dumps(params, ensure_ascii=False)

  return (action_name, selector, value)


async def _get_page_data(
  agent: browser_use.Agent,
) -> tuple[str, list[dict]]:
  """
  Fetch HTML and bounding boxes of [data-index] elements from the Playwright page.

  Returns
  -------
  (raw_html, elements)
      elements: [{index, tag, x, y, width, height}, ...] only elements within the viewport
  """
  try:
    page = await agent.browser_session.get_current_page()
    if page is None:
      return "", []

    raw_html = await page.evaluate("() => document.documentElement.outerHTML")

    elements_json = await page.evaluate("""
      () => Array.from(document.querySelectorAll('[data-index]'))
        .map(el => {
          const rect = el.getBoundingClientRect();
          return {
            index: el.getAttribute('data-index'),
            tag: el.tagName.toLowerCase(),
            x: Math.round(rect.x),
            y: Math.round(rect.y),
            width: Math.round(rect.width),
            height: Math.round(rect.height),
          };
        })
        .filter(el => el.width > 2 && el.height > 2
                   && el.x >= 0 && el.y >= 0)
    """)
    elements: list[dict] = json.loads(elements_json) if elements_json else []

    return raw_html, elements

  except Exception:
    return "", []
