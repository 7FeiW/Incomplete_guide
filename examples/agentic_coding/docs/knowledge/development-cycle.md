# Development Cycle: Agent Runbook

Use plan → develop → validate → summarize for bug fixes, features, refactoring,
tooling, and documentation changes whose outcome is defined by software or
documentation acceptance criteria.

This is an adaptable example. Copy it to `docs/knowledge/development-cycle.md`
in the target project, adapt the paths, checks, and review requirements, and
merge a pointer into its agent entry points. Operational paths below are
relative to that project's root. For design choices, see the
[human guide](../../../../docs/15_Agentic_Workflow.md#choose-a-cycle);
update this explanatory link after copying.

## Inputs and Scope

- Read the requested behavior, allowed changes, repository instructions, and
  relevant architecture, rules, tests, and existing task records.
- Use the documented environment and validation commands. Identify missing
  prerequisites rather than inventing successful output.
- For review or diagnosis alone, inspect and report; do not implement a fix or
  update records unless requested.
- Preserve unrelated edits. Keep commits, publishing, deployment, data changes,
  and other consequential actions within the user's existing authorization.

## 1. Plan

1. Inspect the current implementation, Git revision, working-tree status, and
   relevant diff. Reproduce a reported bug when practical and record the actual
   baseline. Read any existing plan and topic hub before resuming work.
2. Define the intended behavior, affected files, compatibility constraints,
   acceptance criteria, and proportionate checks. Resolve ambiguity that would
   materially change the requested outcome.
3. For a small task, keep a short plan in the task response. For work spanning
   sessions, contributors, or several dependent changes, use `docs/plans/` and
   record the objective, status, owner, progress, checks, and next action there.
4. Use an already accepted plan and the user's implementation request as
   authorization within their scope. Seek a new decision only for a material
   change to the goal, risk, or permitted actions.

## 2. Develop

1. Make focused changes using existing interfaces and conventions. Keep
   unrelated refactors and dependency changes outside the task.
2. Add or adjust tests when they can detect a relevant failure. For a bug fix,
   demonstrate the failure before the fix when practical. For documentation,
   inspect the affected examples, links, and technical meaning.
3. Update affected user documentation, configuration guidance, and architecture
   records when the behavior changes. Record a significant design decision and
   its reason in the plan or established decision record.

## 3. Validate

1. Run the narrowest relevant checks, then broaden to the project-required
   tests, lint, type, build, or compatibility checks appropriate to the change.
   For documentation, check the diff, heading structure, code fences, and
   changed relative links; run safe examples when practical.
2. Record actual commands, exit codes, observed results, environment, and
   unperformed checks. Inspect the final diff against the acceptance criteria
   and permitted paths.
3. Return failures caused by the change to development. Record unrelated
   baseline failures separately. Revisit the plan when validation reveals a
   different requirement or a consequential design choice.
4. Obtain any review required by the project. Distinguish validation that passed
   from review still pending; do not claim another person's approval.

## 4. Summarize and Hand Off

1. State what changed and why, what checks passed or failed, what remains
   unverified, and any compatibility or operational limits.
2. Update the existing plan when record edits are authorized. Include changed
   paths, revision or uncommitted work, evidence, blockers, and next action.
   Use PROPOSED, IN PROGRESS, BLOCKED, COMPLETED, ABANDONED, or SUPERSEDED;
   mark COMPLETED only when acceptance criteria, required checks, and required
   review are satisfied.
3. Refresh a topic hub if the task changes that topic's current state. A small
   standalone fix needs only its task summary or plan. Keep dated details in
   the plan, with links from the hub.
4. At a later resumption, compare the summary and plan with current code, Git
   state, and relevant checks before relying on their conclusions. Preserve
   useful failure causes and rejected design choices when they explain the
   implementation.

Use this handoff format, replacing placeholders with observed information:

```text
Changed: <paths and behavior>.
Verified: <commands, exit codes, and observed results>.
Not verified: <checks not run, pending review, or limitations>.
Repository: <revision and relevant uncommitted changes>.
Plan or hub: <updated record paths, if any>.
Next action: <remaining work and owner, or complete>.
```

## When Research Is Needed

Tests establish only the behavior they check. If the task also asks whether a
method improves a research outcome, identify that question explicitly and use
the [research cycle](research-cycle.md) for the planned comparison, recorded
runs, and interpretation. Keep the development work linked to that plan; do
not manufacture experiment records or findings for routine software changes.

## Stopping Conditions

- Hand off when the requested change, appropriate checks, and required review
  are complete, or when the authorized stage ends.
- If blocked, record the observed problem, missing decision or prerequisite,
  and next action. During review-only work, report it without writing records.
- Do not start deployment, commit changes, or open follow-up work merely to
  complete this cycle; follow the user's scope and project requirements.
