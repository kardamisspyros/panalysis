# SPEC-PHASE-A — Governance & Scaffolding
## No-Code Quant Bot v3.6 — Master Implementation Plan, Phase A

---

## Context

The project is a mature, 30-file Python desktop trading signal generator (CustomTkinter + Bybit API)
with an R offline analytics layer. Phase A establishes the governance scaffolding — CLAUDE.md, domain
rules, and automated lint/guard hooks — before any feature work begins.

**Nothing in this phase modifies application logic or adds features.**

---

## Deliverables

| # | Artifact | Purpose |
|---|----------|---------|
| 1 | `CLAUDE.md` | Project-wide architectural constitution (≤150 lines) |
| 2 | `.claude/rules/async-python.md` | Scoped rule: asyncio constraints |
| 3 | `.claude/rules/ui-tkinter.md` | Scoped rule: CTk UI/logic decoupling |
| 4 | `.claude/hooks/pre_tool_guard.py` | PreToolUse guard script |
| 5 | `.claude/hooks/post_tool_lint.py` | PostToolUse ruff+mypy runner |
| 6 | `.claude/settings.json` | Hook wiring + permission baseline |

---

## Step 1 — `CLAUDE.md`

≤150 lines. Machine-readable headings. Covers: identity, two-layer architecture, JSON bridge
contract, hard rules (no coupling, asyncio mandate, code quality), data/persistence catalogue,
subsystem quick-reference table, DRC decision flow, forbidden vs. correct code patterns.

## Step 2 — `.claude/rules/`

Two scoped rules files with YAML frontmatter `globs:` so Claude Code loads them only when
working on the relevant files:

- `async-python.md` — triggers on `*_async.py`, `engine.py`, `data_bridge.py`,
  `Telegram_notifier.py`, `execution_engine.py`, `live_bridge.py`, `order_manager.py`
- `ui-tkinter.md` — triggers on `main.py`, `ui_builder.py`, `live_trading_app.py`, `app.py`

## Step 3 — Hooks & `settings.json`

- `pre_tool_guard.py` — PreToolUse: exit 2 on `rm -rf` patterns or `.db`/`.json` edits.
- `post_tool_lint.py` — PostToolUse on Edit/Write: runs `ruff` + `mypy` on `.py` targets.
- `settings.json` — wires hooks; preserves existing allow-list from `settings.local.json`.

---

## Files NOT Modified

Any `.py` application file, any `.json` strategy file, any `.db` file, any `.R` file,
`settings.local.json`.
