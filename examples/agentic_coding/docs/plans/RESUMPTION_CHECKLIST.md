# Evidence-Based Resumption Checklist

Use this checklist at the start of a fresh session or before handing an active
task to another agent. It is a template for the target project's `docs/plans/`
directory; replace paths and commands with the project's own record.

- [ ] Choose the [development runbook](../knowledge/development-cycle.md) for
  software or documentation work, or the
  [research runbook](../knowledge/research-cycle.md) for experiments and
  findings. Read the topic hub and relevant findings when they exist, and
  follow the chosen runbook's resumption steps within the authorized scope.
- [ ] Read the active plan's status, objective, latest decision, evidence, and
  next action.
- [ ] Run `git status`, inspect the relevant `git diff`, and run
  `git log --oneline -n 10` from the repository root.
- [ ] Compare the current files, revision, and working tree with the plan's
  assumptions and acceptance criteria.
- [ ] Identify mismatches, missing artifacts, stale documentation, and checks
  that were not run.
- [ ] Report the current state, blockers, and next safe action before editing.
- [ ] When authorized to edit records, correct stale plan state before editing
  code. During review-only work, report the proposed correction without writing.

Do not treat a previous chat transcript as evidence. If it contains a decision
or observed result needed by the next session, verify it against the repository
or recorded artifacts and then add the compact result to the active plan when
record updates are authorized.
