# Shared Project Protocol — Engine-Model-Surrogate

Project Root: `M:\Documents\Engine-Model-Surrogate`
Reference Repo (Read-Only Context if needed): `M:\Documents\Engine Model`

## Multi-Agent Coordination
1. **Claude (`CLAUDE.md`)**: Surrogate Architecture, ML/Physics Core Logic, Training/Numerical Stability, & Final Diff Reviewer.
2. **Gemini / Antigravity (`GEMINI.md`)**: Repo Explorer, Data Pipelines, Feature Engineering/Plotting, Evaluation Harnesses, & Test Suites.
3. **Local Qwen (`qwen2.5-coder:7b`)**: Zero-cost mechanical coder via `local-files` and `ollama-handoff` MCP servers.

## Single Source of Truth: `TASKS.md`
- Read `TASKS.md` before editing any source file.
- NEVER edit files locked under the other agent's `[IN_PROGRESS]` task.
- Claim work by updating `[TODO]` -> `[IN_PROGRESS: claude]` or `[IN_PROGRESS: gemini]` and listing locked files.
- Mark finished work `[READY_FOR_REVIEW]` (for core code) or `[DONE]` (for docs/tests).

## Mandatory Local Offloading (`local-files` & `ollama-handoff` MCP)
Preserve cloud subscription quotas! Both agents run on a workstation with `qwen2.5-coder:7b` (8K context limit on 8 GB VRAM):
- **`local-files` MCP (Use FIRST for existing files)**: Pass file paths inside `M:\Documents\Engine-Model-Surrogate` (or `M:\Documents\Engine Model`) directly so Qwen reads from disk without burning cloud tokens. Keep targets under ~350 lines per call.
- **`ollama-handoff` MCP (`ask_local`, `chat_local`, `summarize_local`)**: Delegate isolated helper functions, NumPy/PyTorch/SciPy boilerplate, unit test scaffolds, docstrings, type hints, regex/config schemas, and file summaries FIRST, then verify the returned code before applying.