# AI use and contributions (DRAFT for the team to edit)

> Status: draft. Each team member should correct their own section before anything from this
> file goes into the report. Check the course's AI-use policy and copy its required wording
> if it has any.

## Tools

- **Claude (Anthropic), via Claude Code.** Used for:
  - code review, refactoring, linting and type fixes, and tests;
  - CI, Dependabot and CodeRabbit setup;
  - the v2 parser, split and stub-finish fixes;
  - the context-cap handling;
  - driving the r3 Colab run from the command line;
  - the offline analyses;
  - drafting and revising the paper and documentation.
- **Automated agent commits.** Commits from the `yb2630-superagent-bot` account say "This is
  by an automated agent, not a human." *[Yanhao: name the tool and describe what it did.]*
- **CodeRabbit.** Automated pull-request review; findings were fixed or answered on each PR.
- **Qwen3-8B-AWQ, served by vLLM.** The model under study (the generator and the smoothing
  step). It is an experimental subject, not a writing aid.

## How AI output was checked

- Every reported number comes from committed artifacts (`results/`), written by code under
  test. Paper numbers were cross-checked against `summary.json`, `bootstrap.json` and
  `results.jsonl`.
- Every change went through a pull request with CI (ruff, mypy, pytest, pre-commit, and the
  paper build) and CodeRabbit review.
- Methodological decisions were made by people. *[List who decided what. Examples: the v2
  rebuild choices (A100, refuse a stub finish with feedback, the same 100-task pilot, keeping
  v1 alongside v2), and counting context-overflow units as caps.]*

## Contributions

*[Each member: 2–4 sentences on what you designed, built, ran, analysed and wrote.]*

- **Kaitlyn Bassford:** *[...]*
- **Yanhao Bai:** *[...]*
