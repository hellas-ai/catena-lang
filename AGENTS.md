# Agent Instructions

## Progressive Discovery

- Start with `README.md` to understand the repository layout, then inspect only the directories relevant to the task.
- Read applicable `AGENTS.md` files before changing files in their scope. Follow more specific instructions in nested directories.
- Use targeted file and symbol searches (`rg --files`, `rg`) to locate relevant code and documentation before reading entire files.
- Expand context incrementally: read the relevant implementation first, then its callers, dependencies, and tests as needed.
- Consult `design/` for relevant design notes when available. Check assumptions against the current implementation.
- Avoid loading the whole repository or generated output into context. Broaden discovery when the evidence requires it.
