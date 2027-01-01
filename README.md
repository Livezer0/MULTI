# agent.py: one project, any model

Start a project with Gemini, continue it with Claude, and each model knows the goal and what happened before. It runs two ways:

| Way | `--model` | What you need |
|---|---|---|
| **No API key** | `claude-cli`, `claude-cli-opus`, `agy` | Your Claude plan or Google AI Pro plan, signed in to its coding CLI |
| API | `claude`, `gemini`, `chatgpt`, `deepseek`, `local` | API keys and `pip install litellm` |

## Important: Gemini Pro plan and Gemini CLI

Google stopped serving Google AI Pro and Ultra plans in **Gemini CLI** on June 18, 2026. Gemini CLI now works only with paid API keys. With a Pro plan, use Google's replacement, **Antigravity CLI** (`agy`). That's why the Gemini alias here is `agy`. (`gemini-cli` also points to it.)

## How the handoff works

Every run reads and writes a `.agent/` folder inside the repo:

| File | What it holds |
|---|---|
| `goal.md` | The overall project goal (you set it with `--goal`) |
| `progress.md` | Status, what's done, open issues, next steps |
| `decisions.md` | Decisions with date and model, oldest first |
| `runs.jsonl` | One line per run: model, task, how it ended, commits |

At the start of each run, the model gets the goal, the latest progress, recent decisions, the last 8 runs and the real git state. At the end, it writes a handoff:
- **API models** call an `update_progress` tool.
- **CLI models** end their answer with a handoff block, which the script saves. If Claude Code forgets, the script asks once more in the same session.
- **Backup:** if no handoff comes, the script adds an automatic note with the changed files.

The script owns `.agent/`. If a model edits it directly, the script undoes that.

## Setup in GitHub Codespaces (no API keys)

1. **Install Claude Code:**
   ```
   curl -fsSL https://claude.ai/install.sh | bash
   ```
   Done when `claude --version` prints a version. If it says "not found", open a new terminal.
2. **Sign in with your Claude plan:** run `claude` and follow the browser prompts, then type `/exit`.
   Done when `claude -p "say hi"` answers without asking you to log in.
   If the Codespace forgets your login after a rebuild, run `claude setup-token` once, then save the token as a Codespaces secret named `CLAUDE_CODE_OAUTH_TOKEN`. The script passes that one variable to Claude Code.
3. **Install Antigravity CLI:**
   ```
   curl -fsSL https://antigravity.google/install.sh | bash
   ```
   Done when `agy --version` prints a version.
4. **Sign in with your Google account:** `agy login --no-browser`, open the link it prints, then paste the code back in.
   Done when `agy login --status` exits without an error. Run `agy models` to see the model names you can use.
5. **Start with Gemini and set the goal once** (run this inside your repo):
   ```
   python agent.py --model agy --no-sync --dir . --commit \
     --goal "Build a FastAPI todo service with SQLite and pytest tests" \
     --task "Set up the project skeleton and one health-check endpoint"
   ```
   Done when `.agent/progress.md` lists next steps.
6. **Check what Claude will see** (no model call, no usage):
   ```
   python agent.py --show-state --dir .
   ```
   Done when you see your goal, Gemini's progress and the git log.
7. **Continue with Claude.** Leave out `--task` to pick up the next steps:
   ```
   python agent.py --model claude-cli --no-sync --dir . --commit
   ```
   Done when `.agent/runs.jsonl` has two lines, one for each model.

You can switch back and forth as often as you like. Each model reads the same `.agent/` folder.

## CLI flags

- `--cli-model opus` picks the model: `sonnet` or `opus` for Claude Code, a name from `agy models` for agy.
- `--cli-permissions safe` (default) lets the CLI edit files and run common test and git commands.
  - For Claude Code, add more commands with `--cli-allow "Bash(make *)"`.
  - For agy, safe mode may block test commands, because agy has no list of allowed commands. Use `full` in a Codespace if it can't run your tests.
- `--cli-permissions full` lets the CLI run any command. Use it only inside a Codespace or container.
- `--cli-timeout 1800` stops a run after 30 minutes.
- `--max-turns`, `--commit`, `--no-sync` and `--goal` work the same as for API models.

## Limits to know

- **Plan usage:** CLI runs count against your plan's usage limits, the same as using the app. In agy, `agy usage` shows what's left.
- **Free plans:** Claude Code needs a paid Claude plan. The free claude.ai plan doesn't include it.
- **Repo settings:** Claude Code runs the repo's own `.claude/settings.json` hooks and `.mcp.json` servers. Only run it on repos you trust.
- **Older agy versions:** some early versions printed nothing when run from a script. If a run ends with "the CLI printed nothing", update agy by running its install command again.
- **API keys:** the script hides API keys from the CLIs, so they use your plan login, not a paid key.

## API models (optional)

These need `pip install litellm` and your keys (`source env.sh`). For example: `python agent.py --model gemini --task "..."`. The two Claude IDs are correct. Check the Gemini, GPT and DeepSeek IDs against each provider's model list. API keys are hidden from the model's shell tool. To let it run `gh pr create`, add `--allow-env GH_TOKEN`.

## Tests

No accounts needed. Both use stand-in programs:
```
python3 -I tests/test_agent.py tests/fake .     # API path, fake LiteLLM
python3 -I tests/test_cli.py tests/fakebin .    # CLI path, fake claude and agy
```
