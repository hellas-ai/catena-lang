# Agent Instructions

## Progressive Discovery

- Start with `README.md` to understand the repository layout, then inspect only the directories relevant to the task.
- Read applicable `AGENTS.md` files before changing files in their scope. Follow more specific instructions in nested directories.
- Use targeted file and symbol searches (`rg --files`, `rg`) to locate relevant code and documentation before reading entire files.
- Expand context incrementally: read the relevant implementation first, then its callers, dependencies, and tests as needed.
- Consult `design/` for relevant design notes when available. Check assumptions against the current implementation.
- Avoid loading the whole repository or generated output into context. Broaden discovery when the evidence requires it.

## README Editing

- Keep `README.md` files minimal: their purpose is to index content and support progressive discovery.
- Use bullet lists of relative links with short descriptions, ordered by the recommended reading path. Prefer lists over tables for indices.
- Link to detailed documents instead of repeating architecture, semantics, proofs, implementation status, or development instructions in a README.
- Keep repository layout and essential build commands brief when included; put detailed instructions in the relevant document or build file.
- Update index links when files are added, moved, consolidated, or removed, and verify that links and section anchors resolve.
- Reuse existing indices rather than adding README files or splitting documents unnecessarily.
