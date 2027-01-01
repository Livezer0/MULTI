"""
Multi-model coding agent with shared project memory.

Any model (Gemini, Claude, GPT, DeepSeek, local) can pick up a project where
another model stopped. The goal, the current progress, the decisions made and a
log of past runs live in plain files under <repo>/.agent/, and every run loads
them into the system prompt, together with the real git state of the repo.

    .agent/goal.md        the overall project goal (set with --goal)
    .agent/progress.md    the current handoff: status, done, open issues, next steps
    .agent/decisions.md   append-only log of decisions, with date and model
    .agent/runs.jsonl     one line per run: model, task, commits, how it ended

Two ways to run a model:
    API (needs API keys, uses LiteLLM):   --model claude | gemini | chatgpt | deepseek | local
    No API key (uses your plan's CLI):    --model claude-cli | claude-cli-opus | agy

Example, no API keys (Gemini plan first, then Claude plan):
    python agent.py --model agy --no-sync --dir . --goal "Build a FastAPI todo service with tests" \
        --task "Set up the project skeleton"
    python agent.py --model claude-cli --no-sync --dir .    # continues from progress.md
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path



def completion(**kwargs):
    """LiteLLM is only needed for the API models, so import it on first use.
    The CLI models (claude-cli, agy) work without it."""
    from litellm import completion as _completion
    return _completion(**kwargs)

# Friendly aliases -> provider/model IDs (update anytime in one place).
# The two Claude IDs are correct. Check the others against each provider's
# model list: a wrong ID only shows up as an error when you run it.
MODEL_ALIASES = {
    "claude": "anthropic/claude-sonnet-5-6",
    "claude-opus": "anthropic/claude-opus-5-6",
    "gemini": "gemini/gemini-3.8-flash",
    "gemini-pro": "gemini/gemini-4-neon",
    "chatgpt": "openai/gpt-6.2-sol",
    "gpt-heavy": "openai/gpt-6.3-astra",
    "deepseek": "deepseek/deepseek-v4-pro",
    "deepseek-fast": "deepseek/deepseek-flash",
    "local": "ollama/qwen2.5-coder:32b",
}

STATE_DIR = ".agent"

# Size limits for what goes into the prompt, so it never grows without bound.
MAX_GOAL_CHARS = 4000
MAX_PROGRESS_CHARS = 8000
MAX_DECISIONS_CHARS = 6000
MAX_RUNS_SHOWN = 8
MAX_TOOL_OUTPUT = 16000

# Environment variables the shell tool never sees (API keys, tokens, secrets).
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)
SECRET_ENV_NAMES = {"REPO_URL"}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def clip(text: str, limit: int, keep: str = "tail") -> str:
    """Trim text to `limit` chars. keep='tail' keeps the newest part (end)."""
    if len(text) <= limit:
        return text
    if keep == "head":
        return text[:limit] + "\n...[trimmed]"
    if keep == "both":
        half = limit // 2
        return text[:half] + "\n...[trimmed]...\n" + text[-half:]
    return "...[older part trimmed]\n" + text[-limit:]


def git(repo_dir: Path, *args: str) -> str:
    """Run a read-only git command, return stdout ('' on failure)."""
    res = subprocess.run(["git", "-C", str(repo_dir), *args],
                         capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else ""


def strip_credentials(url: str) -> str:
    """https://user:token@host/x.git -> https://host/x.git"""
    return re.sub(r"^(https?://)[^@/]+@", r"\1", url or "")


def shell_env(allow: list[str]) -> dict:
    """Environment for run_shell: everything except secrets, unless allowed."""
    env = {}
    for k, v in os.environ.items():
        if k in allow:
            env[k] = v
        elif k in SECRET_ENV_NAMES or SECRET_ENV.search(k):
            continue
        else:
            env[k] = v
    return env


# --------------------------------------------------------------------------
# Repo sync and instructions
# --------------------------------------------------------------------------

def sync_repo(repo_url: str, dest: Path, branch: str = "main") -> None:
    """Clone or update. A token in the URL is used for the network call but
    never saved in .git/config, where the model's tools could read it."""
    clean_url = strip_credentials(repo_url)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--branch", branch, repo_url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "remote", "set-url", "origin", clean_url], check=True)
    else:
        subprocess.run(["git", "-C", str(dest), "checkout", branch], check=True)
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only", repo_url, branch], check=True)


def load_instructions(repo_dir: Path) -> str:
    # Note: anyone who can edit these files can steer the agent. Fine for your
    # own repos; be careful with repos other people control.
    parts = []
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        p = repo_dir / name
        if p.exists():
            parts.append(f"# {name}\n" + clip(p.read_text(encoding="utf-8"), 6000, "head"))
    return "\n\n---\n\n".join(parts)


# --------------------------------------------------------------------------
# Shared project state (.agent/)
# --------------------------------------------------------------------------

class ProjectState:
    def __init__(self, repo_dir: Path):
        self.repo_dir = repo_dir
        self.dir = repo_dir / STATE_DIR
        self.goal_file = self.dir / "goal.md"
        self.progress_file = self.dir / "progress.md"
        self.decisions_file = self.dir / "decisions.md"
        self.runs_file = self.dir / "runs.jsonl"

    def ensure(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _read(p: Path) -> str:
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    # goal -----------------------------------------------------------------
    def goal(self) -> str:
        return self._read(self.goal_file)

    def set_goal(self, goal: str) -> None:
        self.ensure()
        self.goal_file.write_text(goal.strip() + "\n", encoding="utf-8")

    # progress -------------------------------------------------------------
    def progress(self) -> str:
        return self._read(self.progress_file)

    def write_handoff(self, model: str, args: dict) -> None:
        """Rewrite progress.md from the update_progress tool's fields and
        append any new decisions to decisions.md."""
        self.ensure()

        def bullets(items) -> str:
            if isinstance(items, str):
                items = [items] if items.strip() else []
            items = [str(i).strip() for i in (items or []) if str(i).strip()]
            return "\n".join(f"- {i}" for i in items) or "- (none)"

        text = (
            f"# Progress\n\n"
            f"_Last updated {now_iso()} by {model}_\n\n"
            f"## Status\n{str(args.get('status', '')).strip() or '(not given)'}\n\n"
            f"## Done so far\n{bullets(args.get('done'))}\n\n"
            f"## Open issues\n{bullets(args.get('open_issues'))}\n\n"
            f"## Next steps\n{bullets(args.get('next_steps'))}\n"
        )
        self.progress_file.write_text(text, encoding="utf-8")

        new = args.get("new_decisions") or []
        if isinstance(new, str):
            new = [new]
        new = [str(d).strip() for d in new if str(d).strip()]
        if new:
            with self.decisions_file.open("a", encoding="utf-8") as f:
                for d in new:
                    f.write(f"- {now_iso()} ({model}): {d}\n")

    def add_auto_note(self, model: str, reason: str, last_text: str, changed: str) -> None:
        """Fallback when a run ends without a handoff. Keeps the old progress
        and puts a short note at the top so the next model knows."""
        self.ensure()
        old = self.progress()
        old = re.sub(r"## Unfinished run \(automatic note\).*?(?=\n# |\n## Status|\Z)",
                     "", old, flags=re.DOTALL).strip()
        note = (
            f"## Unfinished run (automatic note)\n"
            f"{now_iso()}: {model} stopped without writing a handoff ({reason}).\n"
            f"Check the repo yourself before trusting the sections below.\n"
            f"Files changed in that run:\n{changed or '(none detected)'}\n"
            f"Its last message:\n{clip(last_text or '(empty)', 1500, 'head')}\n"
        )
        body = old if old else "# Progress\n\n(no handoff yet)"
        self.progress_file.write_text(note + "\n\n" + body + "\n", encoding="utf-8")

    # decisions ------------------------------------------------------------
    def decisions(self) -> str:
        return clip(self._read(self.decisions_file), MAX_DECISIONS_CHARS, "tail")

    # runs -----------------------------------------------------------------
    def runs(self, n: int = MAX_RUNS_SHOWN) -> list[dict]:
        if not self.runs_file.exists():
            return []
        rows = []
        for line in self.runs_file.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows[-n:]

    def log_run(self, record: dict) -> None:
        self.ensure()
        with self.runs_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


HANDOFF_START, HANDOFF_END = "<<<HANDOFF", "HANDOFF>>>"
HANDOFF_BLOCK_RULES = (
    "Do not edit anything in the .agent/ folder yourself; the script saves the handoff. "
    "When you are done, END your final message with a handoff block for the next model, "
    "exactly in this form (valid JSON between the two marker lines):\n"
    f"{HANDOFF_START}\n"
    '{"status": "one or two sentences on where the project stands", '
    '"done": ["work completed so far, whole project"], '
    '"open_issues": ["known bugs, failing tests, unknowns"], '
    '"next_steps": ["concrete next actions, most important first"], '
    '"new_decisions": ["decisions made in THIS run, with the reason"], '
    '"run_summary": "one line on what this run did"}\n'
    f"{HANDOFF_END}\n"
    "The next model only knows what you write there."
)


def parse_handoff(text: str) -> dict | None:
    """Find the last handoff block in a CLI model's answer."""
    blocks = re.findall(re.escape(HANDOFF_START) + r"\s*(.*?)\s*" + re.escape(HANDOFF_END),
                        text or "", flags=re.DOTALL)
    for raw in reversed(blocks):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and (data.get("status") or data.get("next_steps")):
            return data
    return None


def repo_snapshot(repo_dir: Path, since_commit: str = "") -> str:
    """What the repo really looks like now, so the model doesn't rely only on
    what an earlier model claimed."""
    parts = []
    log = git(repo_dir, "log", "--oneline", "-n", "15")
    if log:
        parts.append("Recent commits:\n" + log)
    status = git(repo_dir, "status", "--short", "--", ".", f":!{STATE_DIR}")
    parts.append("Uncommitted changes:\n" + (clip(status, 3000, "head") or "(clean)"))
    if since_commit and since_commit != git(repo_dir, "rev-parse", "HEAD"):
        stat = git(repo_dir, "diff", "--stat", since_commit)
        if stat:
            parts.append(f"Changes since the last run started ({since_commit[:8]}):\n"
                         + clip(stat, 3000, "head"))
    return "\n\n".join(parts)


def build_system_prompt(state: ProjectState, repo_dir: Path, model: str, cli: bool = False) -> str:
    runs = state.runs()
    last_start = runs[-1].get("start_commit", "") if runs else ""

    run_lines = []
    for r in runs:
        run_lines.append(
            f"- {r.get('time', '?')} | {r.get('model', '?')} | ended: {r.get('ended', '?')}\n"
            f"  task: {clip(r.get('task', ''), 200, 'head')}\n"
            f"  summary: {clip(r.get('summary', ''), 400, 'head')}"
        )

    sections = [
        "You are an autonomous software engineering agent working inside a git repository. "
        "Read files before editing, keep diffs minimal, and run tests before finishing.",

        f"You are running as {model}. This project is shared between several AI models "
        "(Gemini, Claude, GPT, DeepSeek and others) that take turns. Earlier runs may have been "
        "done by a different model. The sections below are the shared project memory: "
        "treat them as the starting point, but check claims against the actual files and "
        "git state before relying on them.",

        HANDOFF_BLOCK_RULES if cli else
        "Before you finish, ALWAYS call update_progress with an honest handoff: the overall "
        "status, what is done, open issues, concrete next steps, and any new decisions. "
        "The next model only knows what you write there.",

        "## Project goal\n" + (clip(state.goal(), MAX_GOAL_CHARS, "head")
                               or "(no goal set yet; ask the user to set one with --goal)"),

        "## Current progress (handoff from the last run)\n"
        + (clip(state.progress(), MAX_PROGRESS_CHARS, "head") or "(no runs yet)"),

        "## Decisions made so far (newest last)\n" + (state.decisions() or "(none yet)"),

        "## Past runs (newest last)\n" + ("\n".join(run_lines) or "(none yet)"),

        "## Repository state right now\n" + repo_snapshot(repo_dir, last_start),
    ]

    # The CLI tools load AGENTS.md / CLAUDE.md / GEMINI.md themselves.
    instructions = "" if cli else load_instructions(repo_dir)
    if instructions:
        sections.append("## Repository instructions\n" + instructions)

    return "\n\n".join(sections)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

# OpenAI-format tool schema; LiteLLM translates it for Claude, Gemini, DeepSeek, etc.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file relative to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file relative to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run tests, rg, git status/diff, or gh CLI commands inside the repo.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_progress",
            "description": (
                "Save the handoff for the next model (which may be a different AI). "
                "Call this before finishing, and whenever you reach a milestone. "
                "It replaces the current progress, so include everything still true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string",
                               "description": "One or two sentences: where the project stands overall."},
                    "done": {"type": "array", "items": {"type": "string"},
                             "description": "Work completed so far (whole project, not only this run)."},
                    "open_issues": {"type": "array", "items": {"type": "string"},
                                    "description": "Known bugs, failing tests, unknowns."},
                    "next_steps": {"type": "array", "items": {"type": "string"},
                                   "description": "Concrete next actions, most important first."},
                    "new_decisions": {"type": "array", "items": {"type": "string"},
                                      "description": "Decisions made in THIS run, with the reason."},
                    "run_summary": {"type": "string",
                                    "description": "One line: what this run did."},
                },
                "required": ["status", "next_steps", "run_summary"],
            },
        },
    },
]

HANDOFF_TOOL = [t for t in TOOLS if t["function"]["name"] == "update_progress"]


def safe_path(repo_dir: Path, rel_path: str, for_write: bool = False) -> Path:
    root = repo_dir.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):  # startswith() let /repo-evil through
        raise ValueError(f"Blocked path outside the repo: {rel_path}")
    rel = target.relative_to(root)
    if rel.parts and rel.parts[0] == ".git":
        raise ValueError("Blocked: .git is off limits")
    if for_write and rel.parts and rel.parts[0] == STATE_DIR:
        raise ValueError(f"Blocked: use update_progress to change {STATE_DIR}/")
    return target


class ToolRunner:
    def __init__(self, repo_dir: Path, state: ProjectState, model: str, allow_env: list[str]):
        self.repo_dir = repo_dir
        self.state = state
        self.model = model
        self.env = shell_env(allow_env)
        self.handoff_written = False
        self.run_summary = ""

    def execute(self, name: str, args: dict) -> str:
        try:
            if name == "read_file":
                return safe_path(self.repo_dir, args["path"]).read_text(encoding="utf-8")
            if name == "write_file":
                target = safe_path(self.repo_dir, args["path"], for_write=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(args["content"], encoding="utf-8")
                return f"Wrote {args['path']}"
            if name == "run_shell":
                res = subprocess.run(
                    args["command"], shell=True, cwd=self.repo_dir, env=self.env,
                    capture_output=True, text=True, timeout=120,
                )
                return f"EXIT {res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            if name == "update_progress":
                self.state.write_handoff(self.model, args)
                self.handoff_written = True
                self.run_summary = str(args.get("run_summary", "")).strip()
                return "Progress saved. The next model will see it."
        except subprocess.TimeoutExpired:
            return f"Tool error ({name}): command timed out after 120s"
        except Exception as exc:
            return f"Tool error ({name}): {exc}"
        return f"Unknown tool: {name}"


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

def handle_tool_calls(msg, messages: list, tools: ToolRunner) -> None:
    for tc in msg.tool_calls:
        fn_name = tc.function.name
        try:
            fn_args = json.loads(tc.function.arguments or "{}")
            if not isinstance(fn_args, dict):
                raise ValueError("arguments must be a JSON object")
            print(f"  -> {fn_name}({clip(json.dumps(fn_args), 200, 'head')})")
            output = tools.execute(fn_name, fn_args)
        except (json.JSONDecodeError, ValueError) as exc:
            # Hand the error back so the model can retry, instead of crashing.
            print(f"  -> {fn_name}: bad arguments ({exc})")
            output = f"Tool error: could not parse arguments as JSON ({exc}). Try again."
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": clip(output, MAX_TOOL_OUTPUT, "both"),
        })


def ask_for_handoff(model: str, messages: list, tools: ToolRunner, reason: str) -> None:
    """One extra turn that only offers update_progress."""
    messages.append({
        "role": "user",
        "content": (f"The run is ending ({reason}). Call update_progress now with an honest "
                    "handoff for the next model. Do not call any other tool."),
    })
    forced = {"type": "function", "function": {"name": "update_progress"}}
    for choice in (forced, "auto"):  # some providers don't support a forced tool
        try:
            resp = completion(model=model, messages=messages, tools=HANDOFF_TOOL, tool_choice=choice)
        except Exception as exc:
            print(f"[Agent] Handoff request failed with tool_choice={choice!r}: {exc}")
            continue
        msg = resp.choices[0].message
        if getattr(msg, "tool_calls", None):
            messages.append(msg.model_dump(exclude_none=True))
            handle_tool_calls(msg, messages, tools)
        return


def prepare_run(repo_url, workdir: Path, task, goal, branch: str, sync: bool):
    """Shared start of every run: sync the repo, set the goal, pick the task."""
    if sync:
        if not repo_url:
            raise SystemExit("--repo (or REPO_URL) is needed unless you pass --no-sync")
        sync_repo(repo_url, workdir, branch)
    elif not workdir.exists():
        raise SystemExit(f"{workdir} does not exist")

    state = ProjectState(workdir)
    if goal:
        state.set_goal(goal)
    if not state.goal():
        print("[Agent] Warning: no project goal set. Use --goal once so every model knows it.")
    if not task:
        task = ("Continue the project: pick up the next steps from the current progress and "
                "work toward the project goal.")
    return state, task, git(workdir, "rev-parse", "HEAD")


def finish_run(state: ProjectState, workdir: Path, label: str, alias: str, task: str,
               start_commit: str, ended: str, handoff: bool, summary: str,
               last_text: str, commit: bool) -> dict:
    """Shared end of every run: fallback note, optional commit, run log."""
    changed = "\n".join(filter(None, [
        git(workdir, "diff", "--stat", start_commit, "--", ".", f":!{STATE_DIR}") if start_commit else "",
        git(workdir, "status", "--short", "--", ".", f":!{STATE_DIR}"),
    ]))
    if not handoff:
        state.add_auto_note(label, ended, last_text, changed)
        print("[Agent] No handoff from the model; wrote an automatic note to progress.md.")

    if commit and git(workdir, "status", "--porcelain"):
        subprocess.run(["git", "-C", str(workdir), "add", "-A"], check=False)
        subprocess.run(["git", "-C", str(workdir), "commit", "-q", "-m",
                        f"agent({alias}): {clip(task, 60, 'head')}"], check=False)

    record = {
        "time": now_iso(),
        "model": label,
        "task": task,
        "ended": ended if handoff or ended != "finished" else "finished_no_handoff",
        "handoff": handoff,
        "summary": summary or clip(last_text, 300, "head"),
        "start_commit": start_commit,
        "end_commit": git(workdir, "rev-parse", "HEAD"),
    }
    state.log_run(record)
    return record


# --------------------------------------------------------------------------
# API models (LiteLLM, needs API keys)
# --------------------------------------------------------------------------

def run_agent(model_choice: str, repo_url: str | None, workdir: Path, task: str | None,
              goal: str | None = None, max_turns: int = 15, branch: str = "main",
              sync: bool = True, allow_env: list[str] | None = None,
              commit: bool = False) -> dict:
    model = MODEL_ALIASES.get(model_choice.lower(), model_choice)
    state, task, start_commit = prepare_run(repo_url, workdir, task, goal, branch, sync)

    tools = ToolRunner(workdir, state, model, allow_env or [])
    messages = [
        {"role": "system", "content": build_system_prompt(state, workdir, model)},
        {"role": "user", "content": task},
    ]

    print(f"[Agent] Model: {model} | Repo: {workdir}")
    ended, last_text = "max_turns", ""

    try:
        for _ in range(max_turns):
            resp = completion(model=model, messages=messages, tools=TOOLS, tool_choice="auto")
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            last_text = msg.content or last_text

            if not getattr(msg, "tool_calls", None):
                print("\n" + (msg.content or ""))
                ended = "finished"
                break
            handle_tool_calls(msg, messages, tools)
        else:
            print(f"\n[Agent] Stopped after {max_turns} turns without finishing.")

        if not tools.handoff_written:
            ask_for_handoff(model, messages, tools,
                            "the task looks finished" if ended == "finished" else f"it hit {max_turns} turns")
    except KeyboardInterrupt:
        ended = "interrupted"
        print("\n[Agent] Interrupted.")
    except Exception as exc:
        ended = f"error: {exc}"
        print(f"\n[Agent] Run failed: {exc}")

    return finish_run(state, workdir, model, model_choice, task, start_commit, ended,
                      tools.handoff_written, tools.run_summary, last_text, commit)


# --------------------------------------------------------------------------
# Subscription CLIs (no API keys): Claude Code and Antigravity CLI
# --------------------------------------------------------------------------
# These drive the coding CLI you are signed in to with your plan. The CLI has
# its own file and shell tools, so this script only gives it the shared memory
# and reads the handoff block from its final answer.
#
# Claude Code  (`claude`): works with a Claude Pro/Max/Team plan login.
# Antigravity CLI (`agy`): Google's replacement for Gemini CLI. Gemini CLI
#   stopped serving Google AI Pro/Ultra plans on June 18, 2026, so a Gemini
#   Pro plan goes through `agy`.

CLI_ALIASES = {
    # alias: (program, default model; None lets the CLI pick its default)
    "claude-cli": ("claude", "sonnet"),
    "claude-cli-opus": ("claude", "opus"),
    "agy": ("agy", None),
    "gemini-cli": ("agy", None),
}

# Env vars each CLI needs to see. API keys are removed so the CLI uses your
# plan login instead of billing an API key.
CLI_KEEP_ENV = {
    "claude": ["CLAUDE_CODE_OAUTH_TOKEN"],   # from `claude setup-token`, optional
    "agy": [],
}

# With --cli-permissions safe, Claude Code may edit files and run these
# commands without asking (read-only commands such as git status are always allowed).
CLAUDE_SAFE_ALLOW = [
    "Read", "Edit", "Write",
    "Bash(pytest *)", "Bash(python -m pytest *)", "Bash(python3 -m pytest *)",
    "Bash(npm test *)", "Bash(npm run *)", "Bash(rg *)",
    "Bash(git add *)", "Bash(git commit *)",
]


def snapshot_state_files(state: ProjectState) -> dict:
    if not state.dir.exists():
        return {}
    return {p: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}


def restore_state_files(state: ProjectState, saved: dict) -> bool:
    """The script owns .agent/. Undo any edits the CLI model made there."""
    touched = False
    if state.dir.exists():
        for p in state.dir.iterdir():
            if p.is_file() and p not in saved:
                p.unlink()
                touched = True
    for p, data in saved.items():
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
            touched = True
    return touched


def build_cli_command(program: str, prompt: str, model: str | None, context_file: Path,
                      max_turns: int, permissions: str, extra_allow: list[str]) -> list[str]:
    if program == "claude":
        cmd = ["claude", "-p", prompt, "--output-format", "json",
               "--append-system-prompt-file", str(context_file),
               "--max-turns", str(max_turns), "--permission-prompts", "none"]
        if model:
            cmd += ["--model", model]
        if permissions == "full":
            cmd += ["--permission-mode", "bypassPermissions"]
        else:
            cmd += ["--permission-mode", "acceptEdits",
                    "--allowedTools", ",".join(CLAUDE_SAFE_ALLOW + extra_allow)]
        return cmd

    if program == "agy":
        # agy has no system-prompt flag, so the shared memory goes in the prompt.
        full_prompt = context_file.read_text(encoding="utf-8") + "\n\n## Your task for this run\n" + prompt
        cmd = ["agy", "--output-format", "json"]
        if model:
            cmd += ["--model", model]
        if permissions == "full":
            cmd += ["--dangerously-skip-permissions"]
        else:
            cmd += ["--mode", "accept-edits"]
        return cmd + ["-p", full_prompt]   # -p last: it takes the next argument as the prompt

    raise ValueError(f"Unknown CLI program: {program}")


def parse_cli_output(program: str, stdout: str) -> tuple[str, bool, str, str]:
    """Return (answer text, is_error, detail, session_id)."""
    out = (stdout or "").strip()
    if not out:
        hint = " (older agy versions print nothing when piped; update agy by rerunning its installer)" if program == "agy" else ""
        return "", True, "the CLI printed nothing" + hint, ""
    data = None
    for candidate in (out, out.splitlines()[-1]):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return out, False, "not JSON", ""
    if program == "claude":
        text = data.get("result") or ""
        return text, bool(data.get("is_error")), str(data.get("subtype", "")), data.get("session_id", "")
    err = data.get("error")
    detail = json.dumps(err) if err else str(data.get("status", ""))
    return data.get("response") or "", bool(err), detail, data.get("conversation_id", "")


def run_cli_agent(model_choice: str, repo_url: str | None, workdir: Path, task: str | None,
                  goal: str | None = None, max_turns: int = 15, branch: str = "main",
                  sync: bool = True, allow_env: list[str] | None = None, commit: bool = False,
                  cli_model: str | None = None, permissions: str = "safe",
                  extra_allow: list[str] | None = None, timeout: int = 1800) -> dict:
    program, default_model = CLI_ALIASES[model_choice.lower()]
    if not shutil.which(program):
        raise SystemExit(f"`{program}` is not installed or not on PATH. See the README setup steps.")
    model = cli_model or default_model
    label = f"{program}-cli/{model or 'default'}"
    state, task, start_commit = prepare_run(repo_url, workdir, task, goal, branch, sync)
    state.ensure()

    context = build_system_prompt(state, workdir, label, cli=True)
    env = shell_env((allow_env or []) + CLI_KEEP_ENV[program])
    saved = snapshot_state_files(state)

    print(f"[Agent] CLI: {program} | model: {model or 'CLI default'} | Repo: {workdir}")
    if permissions == "full":
        print("[Agent] Full permissions: the CLI can run any command. Use a container or Codespace.")

    ended, text, session = "finished", "", ""
    with tempfile.TemporaryDirectory() as tmp:
        ctx_file = Path(tmp) / "agent-context.md"
        ctx_file.write_text(context, encoding="utf-8")
        cmd = build_cli_command(program, task, model, ctx_file, max_turns, permissions, extra_allow or [])
        try:
            res = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True,
                                 stdin=subprocess.DEVNULL, timeout=timeout)
            text, is_err, detail, session = parse_cli_output(program, res.stdout)
            if "max_turns" in detail:
                ended = "max_turns"
            elif res.returncode != 0 or is_err:
                ended = f"error: exit {res.returncode}, {detail}; {clip(res.stderr.strip(), 300, 'tail')}"
            print("\n" + (text or res.stderr.strip()))
        except subprocess.TimeoutExpired:
            ended = f"timeout after {timeout}s"
        except OSError as exc:
            ended = f"error: could not start {program}: {exc}"
        except KeyboardInterrupt:
            ended = "interrupted"

        handoff = parse_handoff(text)

        # Claude Code can resume the same session, so ask once for a missing handoff.
        if not handoff and program == "claude" and session and not ended.startswith(("timeout", "interrupted")):
            follow = ["claude", "-p", "Reply now with ONLY the handoff block described in your "
                      "instructions. Do not use any tools.", "--resume", session,
                      "--output-format", "json", "--max-turns", "1", "--permission-prompts", "none"]
            try:
                r2 = subprocess.run(follow, cwd=workdir, env=env, capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL, timeout=300)
                handoff = parse_handoff(parse_cli_output(program, r2.stdout)[0])
            except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
                pass

    if restore_state_files(state, saved):
        print(f"[Agent] The model edited {STATE_DIR}/ directly; those edits were undone.")

    summary = ""
    if handoff:
        state.write_handoff(label, handoff)
        summary = str(handoff.get("run_summary", "")).strip()

    return finish_run(state, workdir, label, model_choice, task, start_commit, ended,
                      bool(handoff), summary, text, commit)


def show_state(workdir: Path) -> None:
    state = ProjectState(workdir)
    print(build_system_prompt(state, workdir, "(preview)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-model coding agent with shared project memory")
    parser.add_argument("--model", default="claude",
                        help="API alias (claude, gemini, chatgpt, deepseek, local), provider/model, "
                             "or a no-API-key CLI alias (claude-cli, claude-cli-opus, agy)")
    parser.add_argument("--repo", default=os.environ.get("REPO_URL"), help="Git URL (or set REPO_URL)")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--dir", default="./workspace/repo")
    parser.add_argument("--task", help="What to do this run. Leave out to continue from progress.md")
    parser.add_argument("--goal", help="Set or replace the overall project goal (saved in .agent/goal.md)")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--no-sync", action="store_true", help="Use --dir as is; don't clone or pull")
    parser.add_argument("--commit", action="store_true", help="Commit all changes at the end of the run")
    parser.add_argument("--allow-env", nargs="*", default=[],
                        help="Secret env vars the shell tool may see, e.g. GH_TOKEN for gh pr create")
    parser.add_argument("--cli-model", help="Model for a CLI alias, e.g. sonnet or opus for claude-cli, "
                                            "a slug from `agy models` for agy")
    parser.add_argument("--cli-permissions", choices=["safe", "full"], default="safe",
                        help="safe: edits plus common test/git commands. full: anything (use a container)")
    parser.add_argument("--cli-allow", nargs="*", default=[],
                        help='Extra Claude Code allow rules for safe mode, e.g. "Bash(make *)"')
    parser.add_argument("--cli-timeout", type=int, default=1800, help="Seconds before a CLI run is stopped")
    parser.add_argument("--show-state", action="store_true",
                        help="Print what the next model will see, then exit (no model call)")
    a = parser.parse_args()

    workdir = Path(a.dir)
    common = dict(goal=a.goal, max_turns=a.max_turns, branch=a.branch, sync=not a.no_sync,
                  allow_env=a.allow_env, commit=a.commit)
    if a.show_state:
        show_state(workdir)
    elif a.model.lower() in CLI_ALIASES:
        run_cli_agent(a.model, a.repo, workdir, a.task, cli_model=a.cli_model,
                      permissions=a.cli_permissions, extra_allow=a.cli_allow,
                      timeout=a.cli_timeout, **common)
    else:
        run_agent(a.model, a.repo, workdir, a.task, **common)
