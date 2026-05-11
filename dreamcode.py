#!/usr/bin/env python3
"""
dreamcode.py — ローカルLLM コーディングエージェント (Claude Code風)

起動:
  python dreamcode.py

コマンド:
  /file <path>       — ファイルをコンテキストに追加
  /run <command>     — シェルコマンドを実行してコンテキストに追加
  /grep <pattern>    — ファイルをキーワード検索
  /ls [path]         — ファイル一覧
  /stream            — ストリーミング表示 ON/OFF
  /reset             — 会話履歴をリセット
  /help              — コマンド一覧
  exit               — 終了
"""

import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError
from prompt_toolkit import prompt
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

load_dotenv(Path(__file__).parent / ".env")

_IS_WINDOWS = sys.platform == "win32"
_SHELL_NAME = "powershell" if _IS_WINDOWS else "bash"

DREAMCODE_ART = r"""
██████╗ ██████╗ ███████╗ █████╗ ███╗   ███╗ ██████╗ ██████╗ ██████╗ ███████╗
██╔══██╗██╔══██╗██╔════╝██╔══██╗████╗ ████║██╔════╝██╔═══██╗██╔══██╗██╔════╝
██║  ██║██████╔╝█████╗  ███████║██╔████╔██║██║     ██║   ██║██║  ██║█████╗
██║  ██║██╔══██╗██╔══╝  ██╔══██║██║╚██╔╝██║██║     ██║   ██║██║  ██║██╔══╝
██████╔╝██║  ██║███████╗██║  ██║██║ ╚═╝ ██║╚██████╗╚██████╔╝██████╔╝███████╗
╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝ ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝
"""

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:11434/v1")
API_KEY      = os.getenv("API_KEY", "ollama")

# モデルが生成したファイルの保存先
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "box"))
MODEL        = os.getenv("MODEL", "qwen2.5-coder:1.5b")

# コンテキスト圧縮の閾値（文字数）
MAX_CONTEXT_CHARS = 12000
# 圧縮後に残す直近のやり取り数（user+assistantで1ペア）
KEEP_EXCHANGES = 4

console = Console()
client  = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

# Function Callingを使わずフォーマット指定でファイル保存を制御する。
# 1.5Bモデルが安定して従えるシンプルなルールのみを記載する。
_SHELL_NOTE = (
    "This system runs on Windows. Use PowerShell commands only. "
    "Do NOT use bash commands like touch, open, zip, or #comments."
    if _IS_WINDOWS else
    "This system runs on Linux/macOS. Use bash commands."
)

SYSTEM_PROMPT = f"""You are an expert coding assistant (like Claude Code).

When writing or modifying code files, ALWAYS use this exact format:
```<language>:<filename>
<code here>
```

When suggesting shell commands to run, use:
```{_SHELL_NAME}
<command here>
```

Examples:
- Python file  → ```python:main.py
- C++ file     → ```cpp:hello.cpp
- Run tests    → ```{_SHELL_NAME}\\npython -m pytest

Rules:
- When editing an existing file, use the EXACT same filename. Never rename it.
- Choose a descriptive filename for new files.
- Answer in the same language the user writes in (Japanese is fine).
- Be concise. Code first, brief explanation after.
- {_SHELL_NOTE}"""

LANG_EXT = {
    "python": "py", "py": "py",
    "cpp": "cpp", "c++": "cpp", "c": "c",
    "javascript": "js", "js": "js",
    "typescript": "ts", "ts": "ts",
    "html": "html", "css": "css",
    "bash": "sh", "shell": "sh", "sh": "sh",
    "json": "json", "yaml": "yml", "yml": "yml",
    "rust": "rs", "go": "go", "java": "java",
    "markdown": "md", "md": "md",
}

SYNTAX_LANG = {
    "cpp": "cpp", "c": "c", "py": "python", "js": "javascript",
    "ts": "typescript", "html": "html", "css": "css", "sh": "bash",
    "json": "json", "yml": "yaml", "rs": "rust", "go": "go",
    "java": "java", "md": "markdown",
}

# これらのlang名はファイル保存せずコマンド実行候補とする
RUN_LANGS = {"bash", "sh", "shell", "run", "zsh", "powershell", "ps1"}

HELP_TEXT = """\
[bold]コマンド一覧[/bold]
  [cyan]/file <path>[/cyan]         ファイルをコンテキストに追加
  [cyan]/rename <old> <new>[/cyan]  ファイルを直接リネーム（LLM不要）
  [cyan]/run <command>[/cyan]       シェルコマンドを実行（結果をコンテキストに追加）
  [cyan]/grep <pattern>[/cyan]      ファイルをキーワード検索
  [cyan]/ls [path][/cyan]           ファイル一覧（省略時はカレントディレクトリ）
  [cyan]/stream[/cyan]              ストリーミング表示 ON/OFF（デフォルト: OFF）
  [cyan]/reset[/cyan]               会話履歴をリセット
  [cyan]/help[/cyan]                このヘルプを表示
  [cyan]exit[/cyan]                 終了"""


# ---------------------------------------------------------------------------
# ファイル操作
# ---------------------------------------------------------------------------

def read_file_to_context(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        console.print(f"[red]✗ 見つかりません: {path}[/red]")
        return None
    content = p.read_text(encoding="utf-8", errors="replace")
    console.print(f"[green]✓ 読み込み: {path}[/green]")
    return f"`{path}`\n```{p.suffix.lstrip('.')}\n{content}\n```"


def show_diff_and_confirm(p: Path, new_code: str) -> bool:
    """差分を表示して上書き確認。Trueなら保存OK。"""
    old = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    new = new_code.splitlines(keepends=True)
    diff = list(difflib.unified_diff(old, new, fromfile=f"a/{p}", tofile=f"b/{p}", n=3))

    if not diff:
        console.print(f"[dim]変更なし: {p}[/dim]")
        return False

    console.print(Syntax("".join(diff), "diff", theme="monokai"))
    try:
        ans = prompt(f"上書きしますか？ {p} [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("y", "yes", "はい")


def _find_rename_source(new_code: str, context_files: list[Path]) -> Path | None:
    """新規保存ファイルがリネーム元と思われるcontext_fileを探す（内容類似度70%以上）。"""
    best: tuple[float, Path] | None = None
    for cf in context_files:
        if not cf.exists():
            continue
        try:
            old_code = cf.read_text(encoding="utf-8", errors="replace").strip()
            ratio = difflib.SequenceMatcher(None, old_code, new_code.strip()).ratio()
            if ratio >= 0.7 and (best is None or ratio > best[0]):
                best = (ratio, cf)
        except Exception:
            pass
    return best[1] if best else None


def save_code_blocks(response: str, context_files: list[Path]) -> list[str]:
    """
    コードブロックを保存し、bashブロックは実行候補リストとして返す。
    既存ファイルへの上書きは差分表示＋確認を挟む。
    """
    pattern = r"```(\w+)(?::([^\n]+))?\n(.*?)```"
    matches = re.findall(pattern, response, re.DOTALL)
    counter = 1
    pending_commands: list[str] = []

    for lang, filename, code in matches:
        code = code.strip()
        if not code:
            continue
        lang_lower = lang.lower()

        # bashブロック（ファイル名なし）はコマンド候補として収集
        if lang_lower in RUN_LANGS and not filename:
            pending_commands.append(code)
            continue

        ext = LANG_EXT.get(lang_lower, lang_lower or "txt")
        if filename:
            raw = Path(filename.strip())
            # パス指定がない（ファイル名だけ）なら OUTPUT_DIR に入れる
            p = raw if raw.parent != Path(".") else OUTPUT_DIR / raw
        else:
            p = OUTPUT_DIR / f"output_{counter}.{ext}"
            counter += 1

        if p.exists():
            if not show_diff_and_confirm(p, code):
                continue
            p.write_text(code, encoding="utf-8")
            console.print(f"[yellow]✎ 上書き: {p}[/yellow]")
        else:
            # リネーム検出: 内容が類似するcontext_fileがあればリネーム操作として処理
            old_file = _find_rename_source(code, context_files)
            if old_file:
                # 内容が変わっていれば差分も表示
                old_code = old_file.read_text(encoding="utf-8", errors="replace").strip()
                if old_code != code.strip():
                    old_lines = old_code.splitlines(keepends=True)
                    new_lines = code.splitlines(keepends=True)
                    diff = list(difflib.unified_diff(
                        old_lines, new_lines,
                        fromfile=str(old_file), tofile=str(p), n=3
                    ))
                    if diff:
                        console.print(Syntax("".join(diff), "diff", theme="monokai"))

                try:
                    ans = prompt(f"リネームしますか？ {old_file} → {p} [y/N] ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    continue
                if ans not in ("y", "yes", "はい"):
                    continue

                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(code, encoding="utf-8")
                old_file.unlink()
                context_files.remove(old_file)
                console.print(f"[yellow]✎ リネーム: {old_file} → {p}[/yellow]")
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(code, encoding="utf-8")
                console.print(f"[green]✓ 新規保存: {p}[/green]")

            if p not in context_files:
                context_files.append(p)

        syntax_lang = SYNTAX_LANG.get(p.suffix.lstrip("."), lang_lower)
        console.print(Syntax(code, syntax_lang, theme="monokai", line_numbers=True))

    return pending_commands


# ---------------------------------------------------------------------------
# コマンド実行
# ---------------------------------------------------------------------------

def run_command(cmd: str) -> str:
    """シェルコマンドを実行して出力文字列を返す。"""
    console.print(f"[dim]$ {cmd}[/dim]")
    try:
        if _IS_WINDOWS:
            args = ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd]
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace"
            )
        else:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=30
            )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            console.print(f"[red]exit {result.returncode}[/red]")
        if output.strip():
            console.print(output.rstrip())
        return output or "(出力なし)"
    except subprocess.TimeoutExpired:
        console.print("[red]✗ タイムアウト（30秒）[/red]")
        return "Command timed out after 30 seconds."
    except Exception as e:
        console.print(f"[red]✗ {e}[/red]")
        return str(e)


# ---------------------------------------------------------------------------
# ファイル検索
# ---------------------------------------------------------------------------

def grep_files(pattern: str, path: str = "."):
    """Pythonのreでファイルを再帰検索（Windows/Linuxどちらでも動く）。"""
    try:
        compiled = re.compile(pattern)
    except re.error as e:
        console.print(f"[red]正規表現エラー: {e}[/red]")
        return

    exts = ["py", "js", "ts", "cpp", "c", "go", "rs", "java", "html", "css", "md", "txt", "json", "yml"]
    found = False
    for ext in exts:
        for fp in sorted(Path(path).rglob(f"*.{ext}")):
            if any(part.startswith(".") for part in fp.parts):
                continue
            try:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                for i, line in enumerate(lines, 1):
                    if compiled.search(line):
                        console.print(f"[cyan]{fp}:{i}[/cyan]  {line}")
                        found = True
            except Exception:
                pass

    if not found:
        console.print(f"[dim]ヒットなし: {pattern}[/dim]")


def list_files(path: str = "."):
    target = Path(path)
    if not target.exists():
        console.print(f"[red]✗ 見つかりません: {path}[/red]")
        return
    entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
    for p in entries:
        if p.name.startswith("."):
            continue
        if p.is_dir():
            console.print(f"[blue]{p.name}/[/blue]")
        else:
            console.print(str(p))


# ---------------------------------------------------------------------------
# コンテキスト管理
# ---------------------------------------------------------------------------

def load_project_context() -> str | None:
    """DREAMCODE.md があれば起動時に自動読み込み。"""
    p = Path("DREAMCODE.md")
    if p.exists():
        content = p.read_text(encoding="utf-8", errors="replace")
        console.print("[dim]✓ DREAMCODE.md 読み込み済み[/dim]")
        return content
    return None


def trim_history(history: list[dict], system_content: str) -> list[dict]:
    """コンテキストが長すぎる場合に古いメッセージを削除してsystemを先頭に戻す。"""
    total = sum(len(m.get("content", "")) for m in history)
    if total <= MAX_CONTEXT_CHARS:
        return history

    messages = [m for m in history if m["role"] != "system"]
    keep = messages[-(KEEP_EXCHANGES * 2):]
    console.print(f"[dim]コンテキスト圧縮: {len(messages)}件 → {len(keep)}件[/dim]")
    return [{"role": "system", "content": system_content}] + keep


# ---------------------------------------------------------------------------
# ヘッダー表示
# ---------------------------------------------------------------------------

def print_header():
    console.print(DREAMCODE_ART, style="bold #5B4FD4")
    is_dgx = "8000" in API_BASE_URL
    color = "green" if is_dgx else "#5B4FD4"
    label = "🚀 DGX Spark" if is_dgx else "💻 Local (Ollama)"
    t = Text()
    t.append(f"{label}\n", style=f"bold {color}")
    t.append(f"model : {MODEL}\n", style="dim")
    t.append(f"url   : {API_BASE_URL}", style="dim")
    console.print(Panel(t, border_style=color, padding=(0, 1)))
    console.print("[dim]/file  /run  /grep  /ls  /stream  /reset  /help  exit[/dim]\n")


def check_connection() -> bool:
    try:
        client.models.list()
        return True
    except APIConnectionError:
        return False
    except Exception:
        return True


# ---------------------------------------------------------------------------
# メインループ
# ---------------------------------------------------------------------------

def main():
    print_header()

    OUTPUT_DIR.mkdir(exist_ok=True)

    with console.status("接続確認中..."):
        ok = check_connection()
    if not ok:
        console.print(f"[red]✗ 接続できません: {API_BASE_URL}[/red]")
        console.print("[yellow]Ollama使用時: ollama serve && ollama pull qwen2.5-coder:1.5b[/yellow]")
        sys.exit(1)
    console.print("[green]✓ 接続OK[/green]\n")

    # DREAMCODE.md をシステムプロンプトに付加
    system_content = SYSTEM_PROMPT
    project_ctx = load_project_context()
    if project_ctx:
        system_content += f"\n\n# プロジェクト設定 (DREAMCODE.md)\n{project_ctx}"

    history: list[dict] = [{"role": "system", "content": system_content}]
    context_files: list[Path] = []
    show_stream = False

    while True:
        try:
            user_input = prompt("You> ", history=FileHistory(".dreamcode_history")).strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        # ── 組み込みコマンド ──────────────────────────────────────────────
        if user_input in ("exit", "quit"):
            break

        if user_input == "/help":
            console.print(HELP_TEXT)
            continue

        if user_input == "/reset":
            history = [{"role": "system", "content": system_content}]
            context_files.clear()
            console.print("[dim]✓ リセットしました[/dim]")
            continue

        if user_input == "/stream":
            show_stream = not show_stream
            console.print(f"[dim]ストリーミング表示: {'ON' if show_stream else 'OFF'}[/dim]")
            continue

        if user_input.startswith("/ls"):
            parts = user_input.split(maxsplit=1)
            list_files(parts[1] if len(parts) > 1 else ".")
            continue

        if user_input.startswith("/rename "):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3:
                console.print("[red]使い方: /rename <旧ファイル名> <新ファイル名>[/red]")
            else:
                old_p, new_p = Path(parts[1]), Path(parts[2])
                if not old_p.exists():
                    console.print(f"[red]✗ 見つかりません: {old_p}[/red]")
                else:
                    new_p.parent.mkdir(parents=True, exist_ok=True)
                    old_p.rename(new_p)
                    console.print(f"[yellow]✎ リネーム: {old_p} → {new_p}[/yellow]")
                    if old_p in context_files:
                        context_files.remove(old_p)
                    if new_p not in context_files:
                        context_files.append(new_p)
            continue

        if user_input.startswith("/grep "):
            parts = user_input.split(maxsplit=2)
            grep_files(parts[1], parts[2] if len(parts) > 2 else ".")
            continue

        if user_input.startswith("/run "):
            cmd = user_input[5:].strip()
            output = run_command(cmd)
            history.append({"role": "user", "content": f"```\n$ {cmd}\n{output}\n```"})
            continue

        if user_input.startswith("/file "):
            path_str = user_input[6:].strip()
            content = read_file_to_context(path_str)
            if content:
                p = Path(path_str)
                if p not in context_files:
                    context_files.append(p)
                history.append({"role": "user", "content": content})
            continue

        # ── LLMへのリクエスト ─────────────────────────────────────────────
        history = trim_history(history, system_content)

        # 既存ファイルがコンテキストにある場合はファイル名維持を指示
        message = user_input
        if context_files:
            names = ", ".join(str(f) for f in context_files)
            message += (
                f"\n\n(注意: 既存ファイルを編集する場合は元のファイル名を維持すること。"
                f"ただしリネームを明示的に指示された場合は新しいファイル名を使うこと。"
                f"コンテキスト内ファイル: {names})"
            )

        history.append({"role": "user", "content": message})
        console.print(f"\n[dim]{MODEL}[/dim]")
        console.rule(style="dim")

        stream = client.chat.completions.create(
            model=MODEL,
            messages=history,
            stream=True,
            temperature=0.2,
            max_tokens=4096,
        )

        full_response = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_response += delta
            if show_stream:
                console.print(delta, end="")

        if show_stream:
            print()

        # コードブロック以外の説明文だけ表示（ストリーム表示OFFの場合）
        if not show_stream:
            text_only = re.sub(r"```.*?```", "", full_response, flags=re.DOTALL).strip()
            if text_only:
                console.print(text_only)
        print()

        history.append({"role": "assistant", "content": full_response})

        # コード保存 & bashブロック実行候補の処理
        pending_cmds = save_code_blocks(full_response, context_files)

        for cmd in pending_cmds:
            console.print(f"\n[cyan]実行候補:[/cyan] [bold]$ {cmd}[/bold]")
            try:
                ans = prompt("実行しますか？ [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                continue
            if ans in ("y", "yes", "はい"):
                output = run_command(cmd)
                # 実行結果をコンテキストに追加してモデルがデバッグできるようにする
                history.append({
                    "role": "user",
                    "content": f"コマンド実行結果:\n```\n$ {cmd}\n{output}\n```",
                })

    console.print("[dim]終了[/dim]")


if __name__ == "__main__":
    main()
