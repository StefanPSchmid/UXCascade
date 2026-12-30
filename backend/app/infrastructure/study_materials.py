"""Explicit, read-only study materials and per-session entry tools."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

if TYPE_CHECKING:
  from browser_use import Tools

EntryMode = Literal["manual", "clipboard", "upload", "choice"]


def read_input(base: Path, relative: str, *, brief: bool = False) -> str:
  path = base / relative
  allowed = {".md", ".txt"} if brief else {".tsv", ".csv", ".txt"}
  if (
    Path(relative).is_absolute()
    or path.suffix.lower() not in allowed
    or path.is_symlink()
    or not path.is_file()
  ):
    raise ValueError(
      f"Expected a relative path to an existing {sorted(allowed)} file: {relative}"
    )
  text = path.read_text(encoding="utf-8-sig")
  if not text.strip() or "\0" in text:
    raise ValueError(f"Expected nonempty text in {relative}")
  return text


def snapshot_files(directory: Path, contents: dict[str, str]) -> dict[str, Path]:
  """Freeze the files that were validated before starting any sessions."""
  if not contents:
    return {}
  directory.mkdir(mode=0o700, exist_ok=False)
  paths = {}
  for name, text in contents.items():
    if Path(name).name != name or name in {"", ".", ".."}:
      raise ValueError("Material names must be plain filenames")
    path = directory / name
    with path.open("x", encoding="utf-8", newline="") as stream:
      stream.write(text)
    paths[name] = path
  return paths


def digest(text: str) -> str:
  return hashlib.sha256(text.encode("utf-8")).hexdigest()


def instructions(files: dict[str, Path], mode: EntryMode) -> str:
  if not files:
    return ""
  lines = [
    "You can append text with write_note and retrieve your own notes with read_notes.",
    "Available study files: " + ", ".join(files) + ".",
    "Files are ready to use. Optional read_material(filename, page) previews 10 TSV rows at a time starting at page 1. Previewing a file does not enter it into the website.",
  ]
  if mode != "manual":
    lines.append("Bulk transfers include the entire file without previewing any pages.")
  if mode == "manual":
    lines.append("Enter each cell manually. No bulk transfers are available.")
  if mode in ("choice", "clipboard"):
    lines.append(
      "You may copy_material to the session clipboard and use paste_material on a numbered text field or use the site's paste control. read_clipboard shows text copied in this session across tabs."
    )
  if mode in ("choice", "upload"):
    lines.append("You may use upload_material on a numbered file input.")
  return "\n".join(lines)


class FileChoice(BaseModel):
  filename: str = Field(description="Exact supplied filename, without a path")


class ReadChoice(FileChoice):
  page: int = Field(ge=1, description="TSV preview page, starting at 1")


class FieldChoice(BaseModel):
  index: int = Field(ge=0, description="Target element index from the current page")


class UploadChoice(FileChoice, FieldChoice):
  pass


# All tabs in this disposable browser profile share a private clipboard.
def clipboard_script(
  origin: str, mode: EntryMode, key: str, *, history: bool = False
) -> str:
  enabled = mode in ("clipboard", "choice")
  return (
    """
  (() => {
    if (location.origin !== ORIGIN || window !== window.top || window.__uxStudyClipboard) return;
    const key = KEY;
    const clipboard = Object.freeze({
      readText: async () => ENABLED ? (localStorage.getItem(key) || '') : '',
      writeText: async value => { if (ENABLED) localStorage.setItem(key, String(value)); }
    });
    // Keep only explicit copies. File transfers bypass the history.
    let copied = '';
    const pageClipboard = !HISTORY ? clipboard : Object.freeze({
      readText: clipboard.readText,
      writeText: async value => {
        await clipboard.writeText(value);
        if (ENABLED) copied = String(value);
      }
    });
    if (HISTORY) Object.defineProperty(window, '__uxTakeCopy', {
      value: () => { const value = copied; copied = ''; return value; }
    });
    Object.defineProperty(navigator, 'clipboard', {value: pageClipboard});
    Object.defineProperty(window, '__uxStudyClipboard', {value: clipboard});
    for (const type of ['copy','cut','paste']) {
      document.addEventListener(type, event => {
        event.preventDefault();
        event.stopImmediatePropagation();
        if (!ENABLED) return;
        const field = document.activeElement;
        if (type === 'paste') {
          const text = localStorage.getItem(key);
          if (text) document.execCommand('insertText', false, text);
          return;
        }
        const selected = field?.selectionStart != null
          ? field.value.slice(field.selectionStart, field.selectionEnd)
          : window.getSelection()?.toString();
        if (selected) {
          pageClipboard.writeText(selected);
          if (type === 'cut') document.execCommand('delete');
        }
      }, true);
    }
  })();
  """.replace("ORIGIN", json.dumps(origin))
    .replace("ENABLED", json.dumps(enabled))
    .replace("HISTORY", json.dumps(history))
    .replace("KEY", json.dumps(key))
  )


def pilot_instructions(files: dict[str, Path]) -> str:
  lines = []
  for name, path in files.items():
    if name.endswith(".tsv"):
      rows = path.read_text(encoding="utf-8").splitlines()
      lines.append(f"{name} · {len(rows) - 1} rows · " + ", ".join(rows[0].split("\t")))
  lines.append(
    "Your files are ready for use. Spend your action budget on the task. "
    "Avoid repeating inspections unless you need new information. "
    "Before committing an action, compare the visible state with your task requirements, "
    "including when repeating work. Keep track of what you actually completed. "
    "If an action appears ineffective, "
    "check the visible feedback and decide whether to try a different approach. "
    "When you copy a value on the page, the clipboard history gives it a reference "
    "such as @clip12. In any measure_reaction field, you can paste a reference "
    "instead of retyping the exact text. You choose which text goes in each field."
  )
  return "\n".join(lines)


class Empty(BaseModel):
  pass


class Note(BaseModel):
  text: str = Field(min_length=1, max_length=4096)


def origin_for(url: str) -> str:
  parts = urlsplit(url)
  return f"{parts.scheme}://{parts.netloc}"


def register_material_tools(
  tools: "Tools",
  files: dict[str, Path],
  mode: EntryMode,
  origin: str,
  *,
  pilot_tools: bool = False,
) -> None:
  """Register only named inputs. No action accepts an arbitrary filesystem path."""
  from browser_use import ActionResult

  notes: list[str] = []

  def preview(text: str, label: str):
    return ActionResult(
      extracted_content=text,
      long_term_memory=label,
      include_extracted_content_only_once=True,
    )

  @tools.action("Append your own text to your session notes.", param_model=Note)
  async def write_note(params: Note):
    if sum(map(len, notes)) + len(params.text) > 16000:
      return ActionResult(error="Session notes full")
    notes.append(params.text)
    return "Note saved"

  @tools.action("Read your notes from this session.", param_model=Empty)
  async def read_notes(params: Empty):
    return preview("\n".join(notes) or "No notes", "Read session notes")

  def resolve(name: str) -> Path:
    if name not in files:
      raise ValueError("Choose one of the supplied filenames")
    return files[name]

  @tools.action("Read a supplied study file.", param_model=ReadChoice)
  async def read_material(params: ReadChoice):
    text = resolve(params.filename).read_text(encoding="utf-8")
    page = params.page
    lines = text.splitlines(keepends=True)
    label = f"Read {params.filename}"
    if params.filename.lower().endswith(".tsv") and len(lines) > 11:
      count = len(lines) - 1
      total = (count + 9) // 10
      if page > total:
        return ActionResult(error=f"Choose page 1 to {total}")
      label += f", page {page} of {total} ({count} rows)"
      if page < total and not pilot_tools:
        label += ". Next page action: " + json.dumps(
          {"read_material": {"filename": params.filename, "page": page + 1}}
        )
      start = 1 + (page - 1) * 10
      text = label + "\n" + lines[0] + "".join(lines[start : start + 10])
    elif page != 1:
      return ActionResult(error="This file has one page")
    return ActionResult(
      extracted_content=text,
      long_term_memory=label,
      include_extracted_content_only_once=True,
    )

  if mode == "manual":
    # Keep browser-use's normal typing and action logging. Reject multi-cell input.
    action = tools.registry.registry.actions["input"]
    original = action.function

    async def single_cell(*, params, **kwargs):
      if any(char in params.text for char in "\t\r\n"):
        return ActionResult(error="Manual entry requires one cell per action")
      return await original(params=params, **kwargs)

    action.function = single_cell

  async def selected(session, index):
    if origin_for(await session.get_current_page_url()) != origin:
      raise ValueError("Study files are restricted to the configured site")
    node = await session.get_element_by_index(index)
    if node is None or node.target_id != session.agent_focus_target_id:
      raise ValueError("Select an available element on the current page")
    return node

  if mode in ("choice", "clipboard"):

    @tools.action("Read text copied to the private clipboard.", param_model=Empty)
    async def read_clipboard(params: Empty, browser_session):
      page = await browser_session.get_current_page()
      if page is None:
        return ActionResult(error="No active page")
      text = await page.evaluate(
        """(origin) => {
        if (location.origin !== origin || !window.__uxStudyClipboard) return '';
        return window.__uxStudyClipboard.readText();
      }""",
        origin,
      )
      return preview(text or "Empty clipboard", "Read session clipboard")

    @tools.action(
      "Copy a whole study file to the private clipboard.", param_model=FileChoice
    )
    async def copy_material(params: FileChoice, browser_session):
      text = resolve(params.filename).read_text(encoding="utf-8")
      page = await browser_session.get_current_page()
      if page is None:
        return ActionResult(error="No active page")
      copied = await page.evaluate(
        """(origin, text) => {
          if (location.origin !== origin || !window.__uxStudyClipboard) return '';
          return window.__uxStudyClipboard.writeText(text).then(() => 'copied');
        }""",
        origin,
        text,
      )
      if copied != "copied":
        return ActionResult(error="Session clipboard unavailable")
      return f"Copied {params.filename} to the session clipboard"

    @tools.action(
      "Replace the selected text field with clipboard contents.",
      param_model=FieldChoice,
    )
    async def paste_material(params: FieldChoice, browser_session):
      node = await selected(browser_session, params.index)
      cdp = await browser_session.cdp_client_for_node(node)
      send = cdp.cdp_client.send
      resolved = await send.DOM.resolveNode(
        params={"backendNodeId": node.backend_node_id}, session_id=cdp.session_id
      )
      result = await send.Runtime.callFunctionOn(
        params={
          "objectId": resolved["object"]["objectId"],
          "functionDeclaration": """async function(origin) {
            if (location.origin !== origin || !window.__uxStudyClipboard ||
                !this.matches('textarea,input[type=text],input:not([type])') ||
                this.disabled || this.readOnly || !this.isConnected) return null;
            const text = await window.__uxStudyClipboard.readText();
            if (!text || (this.tagName === 'INPUT' && /[\\t\\r\\n]/.test(text.trimEnd()))) return null;
            this.focus();
            this.select();
            return document.activeElement === this ? text : null;
          }""",
          "arguments": [{"value": origin}],
          "awaitPromise": True,
          "returnByValue": True,
        },
        session_id=cdp.session_id,
      )
      text = result.get("result", {}).get("value")
      if not isinstance(text, str) or not text:
        return ActionResult(error="Clipboard empty or selected field cannot accept it")
      await send.Input.insertText(params={"text": text}, session_id=cdp.session_id)
      return f"Sent clipboard text to element {params.index}. Verify the result."

  if mode in ("choice", "upload"):

    @tools.action(
      "Upload a supplied file to the selected file input.", param_model=UploadChoice
    )
    async def upload_material(params: UploadChoice, browser_session):
      path = resolve(params.filename)
      node = await selected(browser_session, params.index)
      if node.tag_name != "input" or (node.attributes or {}).get("type") != "file":
        return ActionResult(error="Select a file input")
      cdp = await browser_session.cdp_client_for_node(node)
      await cdp.cdp_client.send.DOM.setFileInputFiles(
        params={"backendNodeId": node.backend_node_id, "files": [str(path)]},
        session_id=cdp.session_id,
      )
      return f"Attached {params.filename} to element {params.index}"
