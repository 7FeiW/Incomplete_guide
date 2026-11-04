# Project context

This illustrative project trains image classifiers from sample manifests.

## Canonical knowledge

- Architecture and entry points: [docs/architecture.md](docs/architecture.md)
- Plans and their statuses: [docs/plans/](docs/plans/)
- Shared constraints: [docs/rules/](docs/rules/)

## Environment and validation

- Use the uv project environment; setup is documented in README.md.
- Focused tests: `uv run pytest tests/test_dataset.py -q`
- Full tests: `uv run pytest tests -q`
- Lint for this task: `uv run ruff check src/project/dataset.py tests/test_dataset.py`

## Workflow

- For software or documentation work, read the
  [development runbook](docs/knowledge/development-cycle.md). For experiments
  and scientific findings, read the
  [research runbook](docs/knowledge/research-cycle.md). Follow the relevant
  stage within the user's authorized scope, including at resumption and handoff.
- Read the architecture, shared constraints, and relevant plan before editing.
- State assumptions and distinguish evidence from hypotheses.
- Make only changes required by the task.
- Do not commit, submit cluster jobs, or modify datasets unless requested.

### Orchestrate with Subagents

- Delegate code, configuration, and documentation implementation to
  subagents. The main agent coordinates and does not implement delegated work;
  it reviews every returned diff, runs relevant validation, and decides
  whether the result meets the task. Handle quick questions and single lookups
  directly when delegation would add overhead without useful parallel work.
- Split larger tasks into bounded assignments with clear file or behavior
  scope. Run independent assignments in parallel and order dependent changes.
  Use an inexpensive model for mechanical edits or searches, a mid-tier model
  for most implementation, and the strongest available model for subtle model
  or loss mathematics, difficult debugging, cross-module design, or work a
  less capable agent could not complete.
- Give each subagent a self-contained brief stating the goal, permitted files,
  applicable `AGENTS.md` files and the rules they link to, the required
  environment and interpreter, expected report contents, and validation
  expectations. This example uses the documented `uv` project environment;
  use its `uv run` commands above. Name the actual interpreter when assigning
  work. A POSIX virtual environment may use `.venv/bin/python` (Windows:
  `.venv\Scripts\python.exe`) only when that environment is present and
  intended for the project.
- Before accepting or handing back work, inspect every diff, confirm its
  scope, and run relevant validation end to end. Report actual failures and
  unrun checks clearly; do not claim success without observed evidence. Do not
  commit unless requested.
- Follow the [development runbook's validation procedure](docs/knowledge/development-cycle.md#3-validate)
  and the root guide's [Orchestrate with Subagents](../../docs/15_Agentic_Workflow.md#orchestrate-with-subagents)
  section.
