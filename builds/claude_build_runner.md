# Claude Build Runner

Build files in this folder are automated feature scaffolds. Each file contains a
`PROMPTS` list that Claude executes sequentially to build a complete feature from
schema through UI wiring.

## How to run a build file

Open a terminal in the project root and run:

```
python builds/build_portfolio_tab.py
```

The runner:
1. Prints each prompt's label and sends it to `claude -p` with `Edit,Write,Read,Bash` tools.
2. Pauses after each prompt and asks for confirmation before proceeding.
3. Stops immediately on any non-zero exit code and tells you which prompt failed.
4. Expects you to read the output above each pause and press Enter only when satisfied.

To stop mid-run, type `stop` at the confirmation prompt or press Ctrl+C.

## PROMPTS list format

```python
PROMPTS = [
    """
Prompt 0 text — usually a read-only context/survey prompt.
Do NOT write any code yet.
""",
    """
Task 1 of N — short label here.

<detailed instructions>

After writing, run:
python -c "..."
Confirm it passes before marking done.
""",
    # ... one entry per task
]
```

Rules for a well-formed PROMPTS list:
- **Prompt 0** must be a context/survey prompt that reads existing files and confirms
  understanding. It must end with "Do NOT write any code yet."
- Each subsequent prompt must have a `Task N of N` header so progress is easy to track.
- Every task prompt must include a verification step: a `python -c "..."` one-liner
  that can be run to confirm the deliverable works before the runner moves on.
- Prompts are sent verbatim to Claude — no templating or variable substitution.
- Tasks must be ordered so each one's inputs (files, schemas, connectors) already
  exist when it runs. Dependencies flow top to bottom only.

## Adding a new build file

1. Copy the structure from `build_portfolio_tab.py`.
2. Update `PROJECT_PATH` if building for a different repo.
3. Set `PROMPTS` to your ordered task list following the format above.
4. Name the file `build_<feature_name>.py`.
5. Run it from the project root: `python builds/build_<feature_name>.py`

## Files in this folder

| File | Feature | Prompts |
|------|---------|---------|
| build_portfolio_tab.py | Portfolio & Risk Tab (CTk tab, connectors, risk/Greeks engine) | 9 (0–8) |
