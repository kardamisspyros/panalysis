#!/usr/bin/env python3
"""
AI Orchestrator for pending_tasks.md → Claude Code  (Gemini edition)
----------------------------------------------------------------------
Χρησιμοποιεί το ΔΩΡΕΑΝ Gemini API ως orchestrator και το Claude Code CLI
ως executor.

Setup:
    pip install google-genai python-dotenv
    # Βάλε στο .env: GEMINI_API_KEY=AIzaxxxxxxxxxx

Usage:
    python orchestrator_gemini.py                          # uses ./pending_tasks.md
    python orchestrator_gemini.py --path "C:\full\path\to\pending_tasks.md"
    python orchestrator_gemini.py --dry-run                # δες το prompt, μη τρέξεις τίποτα
    python orchestrator_gemini.py --yes                    # χωρίς confirmations
    python orchestrator_gemini.py --max-tasks 1            # τρέξε μόνο 1 task
"""

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from google import genai

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ORCHESTRATOR_MODEL = "gemini-2.0-flash"   # Δωρεάν, γρήγορο, έξυπνο
CLAUDE_CODE_CMD    = "claude"             # Claude Code CLI command
# ─────────────────────────────────────────────


ORCHESTRATOR_PROMPT = """
You are an AI orchestrator for a software project. You receive the full
content of a structured project memory file (pending_tasks.md) and must
decide what to do next.

The file is a rich project journal containing:
- YAML frontmatter (metadata)
- Checkbox tasks:  - [ ] pending   - [x] done
- Why/How context blocks explaining motivation and approach
- Execution rules (Hard Rules, security triggers, ordering constraints)
- Dependencies between tasks ("Do NOT start X until Y is reviewed")
- RESUME POINT markers showing where to continue
- Status headers tracking progress
- Baseline data (test counts, commit hashes) for regression checks
- Cross-links to other memory files ([[wiki-link]] syntax)
- Session history and timestamps

Your job:
1. Read and fully understand the entire file.
2. Identify the single most appropriate NEXT task to work on, respecting:
   - All explicit dependencies and ordering constraints
   - RESUME POINT markers (these have highest priority)
   - Hard Rules and security constraints (never violate them)
   - The project's current state (what is done vs pending)
3. Build a precise, self-contained prompt for Claude Code that includes:
   - The exact task description
   - All relevant Why/How context
   - Any rules or constraints that apply to this task
   - Baseline data needed for verification (test counts, etc.)
   - References to related files/functions mentioned in the task
4. Decide if there are any more tasks after this one.

Respond ONLY with a valid JSON object — no markdown fences, no extra text, nothing before or after the JSON:
{
  "next_task_id": "short identifier, e.g. '2.3' or 'Freedom24-Phase1'",
  "next_task_summary": "one-line human-readable summary",
  "claude_code_prompt": "full, ready-to-paste prompt for Claude Code — be detailed, include all context",
  "update_instructions": "what to mark as done / what status to update in the file after completion",
  "has_more_tasks": true,
  "reasoning": "brief explanation of why this task was chosen next"
}

If there are no more pending tasks, return:
{
  "next_task_id": null,
  "next_task_summary": "All tasks complete",
  "claude_code_prompt": null,
  "update_instructions": null,
  "has_more_tasks": false,
  "reasoning": "No unchecked tasks remain"
}

Here is the full pending_tasks.md:

{file_content}
""".strip()


UPDATE_PROMPT = """
You are a precise file editor. You receive:
1. The original content of pending_tasks.md
2. A completed task ID and summary
3. Instructions on what to mark as done / update

Apply the updates to the file content:
- Mark the relevant  - [ ]  checkbox(es) as  - [x]
- Update any STATUS header that references this task
- Add today's date ({today}) in ISO format next to newly completed items, e.g.  (2026-06-04)
- Update the "Last updated" timestamp if present
- Do NOT change anything else — preserve all context, rules, cross-links, prose

Respond ONLY with the full updated file content, nothing else — no explanations, no fences.

Completed task ID: {task_id}
Task summary: {task_summary}
Update instructions: {update_instructions}

Original file content:
{file_content}
""".strip()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gemini-powered AI Orchestrator for pending_tasks.md → Claude Code"
    )
    parser.add_argument("--path", default=None,
                        help="Full path to pending_tasks.md (default: looks in current folder)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the next Claude Code prompt but do NOT execute it")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip confirmation prompts between tasks")
    parser.add_argument("--max-tasks", type=int, default=0,
                        help="Stop after N tasks (0 = unlimited)")
    return parser.parse_args()


def find_tasks_file(explicit_path=None) -> Path:
    """Find pending_tasks.md — explicit path, current dir, or memory subdir."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        print(f"❌  File not found: {p}")
        sys.exit(1)

    # Try current directory
    candidates = [
        Path("pending_tasks.md"),
        Path("memory") / "pending_tasks.md",
        Path(".claude") / "pending_tasks.md",
    ]
    for c in candidates:
        if c.exists():
            print(f"📄  Found: {c.resolve()}")
            return c

    print("❌  Could not find pending_tasks.md.")
    print("    Χρησιμοποίησε: python orchestrator_gemini.py --path \"C:\\full\\path\\to\\pending_tasks.md\"")
    sys.exit(1)


def read_tasks_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_tasks_file(path: Path, content: str):
    path.write_text(content, encoding="utf-8")


def call_gemini(client, prompt: str) -> str:
    """Call Gemini and return the text response."""
    response = client.models.generate_content(
        model=ORCHESTRATOR_MODEL,
        contents=prompt
    )
    return response.text.strip()


def get_next_task(client, file_content: str) -> dict:
    """Ask Gemini which task to do next."""
    print("🧠  Gemini is reading pending_tasks.md …")
    prompt = ORCHESTRATOR_PROMPT.replace("{file_content}", file_content)
    raw = call_gemini(client, prompt)

    # Strip accidental markdown fences
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)

    try:
        return json.loads(raw)
    except Exception as e:
        print(f"❌  Failed to parse Gemini response as JSON:\n{raw}")
        raise e


def update_tasks_file_content(client, file_content: str,
                               task_id: str, task_summary: str,
                               update_instructions: str) -> str:
    """Ask Gemini to update the file after task completion."""
    print("📝  Updating pending_tasks.md …")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = (UPDATE_PROMPT
              .replace("{today}", today)
              .replace("{task_id}", task_id)
              .replace("{task_summary}", task_summary)
              .replace("{update_instructions}", update_instructions)
              .replace("{file_content}", file_content))
    return call_gemini(client, prompt)


def run_claude_code(prompt: str) -> int:
    """Run Claude Code CLI with the given prompt. Returns exit code."""
    print(f"\n{'─'*60}")
    print("🚀  Running Claude Code …")
    print(f"{'─'*60}\n")
    result = subprocess.run(
        [CLAUDE_CODE_CMD, "--print", prompt],
        text=True
    )
    return result.returncode


def confirm(message: str) -> bool:
    while True:
        ans = input(f"\n{message} [y/n] ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False


def banner(text: str, char: str = "═"):
    width = 60
    print(f"\n{char * width}")
    for line in textwrap.wrap(text, width - 4):
        print(f"  {line}")
    print(f"{char * width}\n")


def main():
    args = parse_args()
    tasks_path = find_tasks_file(args.path)

    # Verify API key
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌  GEMINI_API_KEY not found.")
        print("    Βάλε στο .env: GEMINI_API_KEY=AIzaxxxxxxxxxx")
        sys.exit(1)

    # Init Gemini (νέο google-genai package)
    client = genai.Client(api_key=api_key)

    banner(f"AI Orchestrator (Gemini)  →  {tasks_path}", "═")
    if args.dry_run:
        print("⚠️   DRY RUN MODE — Claude Code will NOT be executed\n")

    tasks_run = 0

    while True:
        file_content = read_tasks_file(tasks_path)
        decision = get_next_task(client, file_content)

        if not decision.get("has_more_tasks") or decision.get("next_task_id") is None:
            banner("✅  All tasks complete! Nothing left in pending_tasks.md", "═")
            break

        task_id      = decision["next_task_id"]
        task_summary = decision["next_task_summary"]
        cc_prompt    = decision["claude_code_prompt"]
        update_instr = decision["update_instructions"]
        reasoning    = decision["reasoning"]

        banner(f"Next task → [{task_id}]  {task_summary}", "─")
        print(f"💡  Reasoning: {reasoning}\n")
        print("📋  Claude Code prompt preview:")
        print("─" * 60)
        preview = cc_prompt if len(cc_prompt) <= 800 else cc_prompt[:800] + "\n… (truncated)"
        print(preview)
        print("─" * 60)

        if args.dry_run:
            print("\n[DRY RUN] Full prompt would be sent to Claude Code.")
            print("\nFull prompt:\n")
            print(cc_prompt)
            break

        if not args.yes:
            if not confirm("▶  Run this task with Claude Code?"):
                print("⏸   Stopped by user.")
                break

        exit_code = run_claude_code(cc_prompt)
        tasks_run += 1

        if exit_code != 0:
            print(f"\n⚠️   Claude Code exited with code {exit_code}.")
            if not args.yes:
                if not confirm("Continue anyway and mark task as done?"):
                    print("⏸   Stopped after error.")
                    break

        updated_content = update_tasks_file_content(
            client, file_content, task_id, task_summary, update_instr
        )
        write_tasks_file(tasks_path, updated_content)
        print(f"✅  Task [{task_id}] marked complete in {tasks_path}")

        if args.max_tasks and tasks_run >= args.max_tasks:
            banner(f"Reached --max-tasks={args.max_tasks}. Stopping.", "─")
            break

        if not args.yes:
            if not confirm("▶  Continue to next task?"):
                print("⏸   Stopped by user.")
                break

        print()

    banner(f"Session complete. Tasks run: {tasks_run}", "═")


if __name__ == "__main__":
    main()
