# AGENT.md — Notes for AI agents working on `llm_go`

This file records conventions that are **not obvious from the code**. Follow them.

---

## 1. Commit messages MUST be in English

This is the one hard rule. All commits in this repository are written in **English**,
even though code comments, log strings and `README.zh-CN.md` are Chinese.

Format: [Conventional Commits](https://www.conventionalcommits.org/), imperative mood,
subject ≤ 72 chars, no trailing period. Body (optional) is a bullet list in English.

```text
feat: add imatrix-calibrated quantization sweep
fix: drop --chunks 0 which broke perplexity on newer llama.cpp
docs: document speculative decoding flag renames
ui: redesign workflow canvas with dark theme
chore: bump llama.cpp runtime to b11424
ci: cache python wheels in pipeline image
```

```
# BAD — never do this
fix: 修复端到端验证发现的兼容性问题
```

Language split by artifact:

| Artifact | Language |
|---|---|
| Commit subject / body | **English** (mandatory) |
| Code comments | Chinese (match surrounding code) |
| Runtime log lines / CLI help | Chinese |
| `README.md` | English (default, rendered by GitHub) |
| `README.zh-CN.md` | 简体中文 |
| `AGENT.md`, `LICENSE` | English |

### Bilingual README rule

The README exists in two files that must stay in sync:

| File | Language | Role |
|---|---|---|
| `README.md` | English | Default (rendered by GitHub) |
| `README.zh-CN.md` | 简体中文 | Translation |

Both files start with a one-line language switcher linking to the other:

```markdown
> 🌐 **English** | [简体中文](README.zh-CN.md)   <!-- top of README.md -->
> 🌐 [English](README.md) | **简体中文**          <!-- top of README.zh-CN.md -->
```

**Any change to one README must be mirrored in the other in the same commit.**
Translations must be faithful, not summaries: keep the same section order, tables,
code blocks, file paths and numbers. Code blocks and commands are identical in both
files; only prose differs.

---
## 2. Engine and gateway

- Use Python 3.10+ and the dependencies in `requirements.txt`.
- Run `python -m pytest engine/tests -q` from the repository root.
- Keep the engine source under `engine/`. The benchmark entry is `python run.py`,
  which defines `main()` and orchestrates the experiment in `experiment/M4/bench_interference.py`
  (add `--smoke-test` for an offline check).
- The Go gateway lives in `server/`. Use Go 1.22+ and run `go test ./...` there.
- Keep weights in `models/` and generated reports in `out/`. Never commit either.
