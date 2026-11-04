# Research Cycle: Agent Runbook

Use this runbook for plan → development → experiment → finding → summary,
including resumption, handoff, and maintenance of a research topic.

This is an adaptable example. Before adoption, the project owner sets the
project paths, validation commands, experiment storage, review responsibilities,
and permissions. Copy it to `docs/knowledge/research-cycle.md` in the target
project and merge a pointer into its agent entry points. All operational paths
below are relative to that project's root; they describe records to use or
create as needed, not files supplied with this example.

For rationale and diagrams, see the
[human guide](../../../../docs/15_Agentic_Workflow.md#human-guide-and-agent-runbook).
After copying, update this explanatory link to the project's chosen guide.

## Inputs and Scope

- Read the user's requested outcome, permitted files and actions, and current
  project instructions. A review-only request permits inspection and reporting;
  do not update records during that review.
- Identify the topic hub, active plan, relevant findings, run records, and
  available evidence. Use the project's existing locations; the example uses
  `docs/hubs/`, `docs/plans/`, `docs/findings/`, and `docs/history/`.
- Obtain the documented environment, validation commands, artifact locations,
  and responsible human reviewers from project records. Do not invent them.
- Work within the authorized stage. A request to develop code does not by
  itself authorize expensive experiments, cluster submission, data changes,
  commits, publishing, or deletion. Use existing authorization; ask only when a
  necessary action or scientific decision remains outside it.

## Record Authority

| Record | Authoritative content |
| --- | --- |
| Plan | Task objective, acceptance criteria, progress, blockers, checks, and next action |
| Code and configuration | Versioned implementation and experiment setup |
| Run record and artifacts | Execution details, input and output identities, measurements, and analysis provenance |
| Finding | Reviewed interpretation, conditions, uncertainty, and limitations |
| Topic hub | Current topic summary, open threads, owners, and links to those records |
| History | Dated prior context, including rejected approaches and corrections |

Resolve a summary discrepancy against its linked evidence and responsible
record. Do not overwrite evidence to make a summary agree. If the evidence
itself conflicts, record the competing observations and the decision needed.

## 1. Resume from Evidence

1. Read the hub when one exists, then the relevant plan, findings, constraints,
   and experiment records. Follow only the references needed for the task.
2. Inspect the Git revision, working-tree status, relevant diff, and history.
   Preserve unrelated changes. Compare the current files with the plan's
   assumptions and acceptance criteria.
3. Check that required artifacts are accessible and match recorded versions or
   checksums where available. Record what was checked, when, and what could not
   be checked. Missing evidence is not proof that the conclusion was wrong.
4. Report mismatches and the next action. During authorized implementation,
   correct stale task state before relying on it. Ask the responsible person
   about unresolved scientific meaning or a conflict affecting the next action.

## 2. Plan

1. Define the question, scope, comparison or baseline, acceptance criteria,
   affected files, risks, and required validation. Identify the current stage,
   owner, and any permission needed for the proposed work.
2. Record the plan in `docs/plans/` and link it from the topic hub when present.
   Use the project's plan statuses: PROPOSED, IN PROGRESS, BLOCKED, COMPLETED,
   ABANDONED, or SUPERSEDED. Preserve the reason for stopped work and link a
   replacement plan when applicable.
3. Resolve scientific choices with the responsible person and obtain acceptance
   of the plan before implementation. An already accepted plan need not be
   approved again unless a consequential change requires a new decision.

## 3. Develop

1. Implement the accepted scope using the existing architecture and conventions.
   Keep code, tests, resolved configurations, and analysis tools reviewable.
2. Run the plan's appropriate software checks in the documented environment.
   Record actual commands, exit codes, observed results, and unperformed checks.
3. Link the implementation revision or uncommitted diff from the plan. Passing
   tests establishes only the behavior they check, not a research conclusion.

Skip development when existing checked tools suffice. For bounded engineering
work, use the [development cycle](development-cycle.md) and link its validation
outcome here when it supports the planned experiment.

## 4. Experiment

1. Run only the authorized comparison or analysis, using the recorded setup.
   Assign a distinct run ID and output location according to project convention.
2. Preserve the command, resolved configuration, code revision and uncommitted
   changes, environment identity, seeds where relevant, input provenance,
   execution status, and output locations in the run record. Link its plan.
3. Validate output completeness and analyze with versioned tools. Record the
   analysis revision and exact result fields supporting any interpretation.
4. Preserve failures and deviations. Return implementation problems to
   development and changes to the research question to planning. Record the
   unfinished stage at handoff; do not label a failed run as a negative finding.

## 5. Record a Finding

Create or update `docs/findings/<topic>.md` with this minimum record:

```markdown
# Finding: <question answered>

- Status: <DRAFT, REVIEWED, UNDER REVIEW, SUPERSEDED, or WITHDRAWN>.
- Owner: <responsible person>.
- Reviewed: <YYYY-MM-DD and human reviewer, or pending>.
- Plan: <link to originating question and comparison>.
- Conclusion: <bounded interpretation>.
- Evidence: <run IDs, analysis revision, exact output fields or tables>.
- Conditions: <dataset version, method, baseline, and metric definition>.
- Limitations: <uncertainty, missing checks, and scope>.
- Correction or successor: <dated reason and link, or none>.
```

Keep new conclusions DRAFT until the responsible person checks the evidence and
scope. Record the actual reviewer; do not claim a review that did not occur. A
supported null or negative result can become REVIEWED. An incomplete run may
support a bounded observation of failure, not a conclusion that the idea cannot
work.

When a bug or conflicting evidence questions a finding, mark it UNDER REVIEW,
flag the hub, and link an investigation plan. After human review, restore
REVIEWED with a dated explanation, mark SUPERSEDED with a successor link, or
mark WITHDRAWN when it should no longer be used. Preserve original conditions
and correction history. A changed dataset alone does not invalidate a finding
explicitly limited to its earlier dataset.

## 6. Summarize and Hand Off

1. Save run evidence, update findings with their actual review status, and
   reconcile the plan's status and next action. Mark COMPLETED only when its
   acceptance criteria, required checks, and review are satisfied.
2. Update the hub from those records: current verdict and evidence links, open
   threads and owners, settled decisions, limitations, and next action. Keep
   all live plans and findings discoverable. For a small topic without a hub,
   put the summary in its plan.
3. Record the hub owner, summary review date and reviewer, and agreed next review
   date or event trigger. State the checks covered by the review. An agent
   consistency check does not establish human acceptance of a scientific claim.
4. Link the hub from the project README. Keep detailed measurements and dated
   narration in their source records; the summary links to them.
5. Review the diff, changed relative links, and heading anchors. Report changed
   paths, actual checks, pending review, uncommitted work, the current stage,
   blockers, and the next action with its owner.

Update the summary even when no finding is ready. A settled topic may have an
open follow-up task; make both states explicit. Feed the next question into a
new or revised plan without starting unrequested work.

## 7. Maintain the Record

Run the relevant checks above at a handoff that changes topic state, topic
closure, an evidence correction, resumption after a long gap, or the owner’s
agreed review date. Record ownership changes in the hub. If the project has no
agreed review interval, propose one appropriate to the topic; do not invent a
policy or schedule an external automation.

Check evidence availability, finding status, plan state, hub consistency, README
navigation, and coverage of live records. Record missing artifacts, assign
recovery work, and flag limitations affecting the current conclusion. Follow
the project's durable-storage arrangements; a recorded path alone does not
establish preservation. Age alone does not invalidate a finding.

### Rotate Dated Material

1. Keep the objective, acceptance criteria, current rationale, open questions,
   and next action in the live plan.
2. Move dated progress and review rounds to a named history file. Record source
   path and revision, original dates, and move date. Preserve substantive text.
3. Link the history from the plan and hub. Append dated corrections or successor
   pointers instead of silently rewriting earlier conclusions.

### Merge Related Records

1. Create a topic document with a current summary and labelled original records.
2. Preserve each original's dates, verdict, limitations, evidence links, and
   source path and revision. Declare heading-level adjustments.
3. Flag contradictory conclusions for review. Repoint live references to the
   appropriate part. Removing former files follows the retirement rules below.

### Retire a Record

1. Confirm the responsible person's approval and that the source is committed
   with no unrecorded edits. Do not commit merely because this runbook says the
   record must be committed; use the user's existing authorization.
2. Move open consequences into an active plan.
3. Record title, status, path, commit containing it, verdict, evidence links,
   and retirement reason in a history index or successor before removal.
4. Preserve rejected approaches and null results with their conditions and
   reasons. Remove only the approved source, then update the hub's record list.

### Validate a Maintenance Operation

Rebase moved relative links, update inbound live references, and check anchors,
including duplicate headings after a merge. Keep a redirect note if external
link compatibility matters. Compare moved sections with the source revision;
account for every section and review changes beyond links and declared heading
adjustments. Verify that the live summary still states the verdict, evidence,
limitations, and next action. Report discrepancies before claiming completion.

## Stopping Conditions

- Stop at the requested stage or accepted completion criteria. Hand off a
  reviewable result; do not expand into a new experiment or follow-up task.
- If a dependency prevents progress, mark the authorized plan update BLOCKED
  with evidence, the decision or resource needed, and a next action. During
  review-only work, report the proposed status change without writing it.
- If a scientific decision, consequential scope change, or new permission is
  required, report the precise decision needed and preserve pending work.
- Never invent measurements, citations, successful checks, or human approval.
  Distinguish observed results, proposed interpretations, and unverified claims.
