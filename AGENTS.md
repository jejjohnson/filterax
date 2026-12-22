# AGENTS.md

Standing instructions for every coding agent working in this repository (Claude Code, Copilot, Codex, …). `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

filterax is ensemble Kalman filters, smoothers and inversion in JAX: one ensemble update, differentiable end to end. Everything is pure JAX on `equinox` modules, and the linear algebra goes through gaussx, so ensemble covariances stay low-rank lineax operators.

All implementation lives in private modules and subpackages of `src/filterax/`; the public API is what `src/filterax/__init__.py` and the public subpackages (`filters`, `smoothers`, `processes`, `smc`, `differentiable`, `optax`, `pipekit`, `utils`) export. The design is in [`docs/design_docs/`](docs/design_docs/README.md): read `boundaries.md` there before adding a dependency or deciding whether something belongs here, and `decisions.md` before reopening a choice.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Coding conventions |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | Test tiers |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation, Notebooks |

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier (no coverage)
uv run poe test-docs        # the tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/filterax
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-serve       # build, then serve public/ at :8000
```

Run part of the suite with plain pytest:

```bash
uv run pytest tests/test_filters.py -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures. Run the slow and integration tests of what you touched too.
2. `uv run --group lint ruff check .`: the entire repo. Never lint a subdirectory: that misses errors in `tests/` and `scripts/` that CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck`.
5. After changing docs or docstrings: `uv run poe docs`.
6. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject; CI checks PR titles. Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- release-please cuts the releases and bumps the version; don't bump it by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing one first, and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues.

The design pages in `docs/design_docs/` are not plans: they are tracked documentation, reviewed in PRs like code.
