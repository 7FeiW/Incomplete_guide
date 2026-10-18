# Agentic Research Workflow: Knowledge, Rules, and Plans

This section follows a sample project that trains image classifiers from sample
manifests. The task is to reject duplicate sample IDs before constructing a
dataset. This continues the example in
[guide section 14](14_Programming_with_LLM_Agents.md#task-requests).
The setup, plans, prompts, and reusable workflow below all use this task.

The workflow applies across LLM agents. The supplementary
[shared documentation examples](../examples/agentic_coding/docs/) contain
the image-classifier architecture and sample plan, plus rules from a Python
mass-spectrometry project that need adaptation before use here. Agent-specific
examples include an [AGENTS.md entry point](../examples/agentic_coding/AGENTS.md)
for Codex and [claude/](../examples/agentic_coding/claude/) for Claude Code.
For a Copilot entry-point template, see the
[Copilot example in guide section 14](14_Programming_with_LLM_Agents.md#copilot-example).

LLM-agent products change frequently. Verify tool-specific feature details in the
official documentation for the agent being configured.

```mermaid
flowchart LR
    H1["Human defines task and accepts plan"] --> A["Agent reads Project Record, Agent Guidance, and Local Context"]
    A --> P["Plan state changes"]
    P --> S["Subagents execute or review bounded work"]
    S --> E["Evidence and artifacts"]
    E --> H2["Human review"]
    H2 --> R["Project Record updated"]
    R --> N["Next cycle"]
```

**Figure 1. 30-second mental model.** The Project Record persists across
cycles; Agent Guidance constrains how work is done, while Local Context helps
only the current session. Human review is the decision gate before the record
becomes the starting evidence for the next task.

## Table of Contents

1. [The Idea](#the-idea)
   - [Project Record](#project-record)
     - [Plan → Development → Experiment → Finding → Summary](#plan--development--experiment--finding--summary)
   - [Agent Guidance](#agent-guidance)
     - [Configure Subagents by Role](#configure-subagents-by-role)
     - [Security and Permissions](#security-and-permissions)
   - [Local Context](#local-context)
2. [Step-by-Step Setup](#step-by-step-setup)
3. [An Agent-Assisted Task Example](#an-agent-assisted-task-example)
4. [Reusable Workflows](#reusable-workflows)
   - [Maintain the Research Record](#maintain-the-research-record)
5. [Failure Modes and Recovery](#failure-modes-and-recovery)
6. [Evaluation and Observability](#evaluation-and-observability)
7. [System Audit](#system-audit)
8. [Non-Goals and Adoption Path](#non-goals-and-adoption-path)
9. [What to Ask an LLM AGNET](#what-to-ask-an-llm-agnet)
10. [Further Reading](#further-reading)

## The Idea

The core idea of this workflow is to let **large language model (LLM) agents**
continue work across sessions while keeping a human in control.
Version-controlled documentation holds shared project memory, such as knowledge,
project rules, and plans. **Humans remain responsible for scientific decisions,
consequential actions, and final results.** Humans should track and verify all
project records.

Both an LLM agent and a human need information to perform each task well. This
document uses these three terms consistently:

| Layer | Source of truth? | Lifetime | Who writes | Examples |
| --- | --- | --- | --- | --- |
| **Project Record** | Yes | Persistent and version-controlled | Humans; agents through review | `docs/plans/`, `docs/knowledge/`, `docs/findings/` |
| **Agent Guidance** | Yes, for operating constraints | Versioned | Maintainers | Instructions, scoped rules, hooks |
| **Local Context** | No | Session or cache | Tool or runtime | Chat history, temporary files |

The distinction prevents a common failure: treating chat history as project
memory. If another person or a fresh session must rely on it, review it and add
it to the Project Record.

The layers mean:

1. **Project record:** Version-controlled knowledge, plans, project rules, and
   research working notes shared by humans and LLM agents. These records help
   teams track tasks, results, decisions, and setup procedures, even when no LLM
   agent is involved.
2. **Agent guidance:** Information about how an agent finds information and
   works. These instructions explain how work must be performed and which
   actions are prohibited. Some rules and engineering choices exist specifically
   to reduce the impact of LLM errors and fabricated claims.
3. **Local context:** Temporary task context, such as chat history and local
   memory. Local context can help an agent continue, but it is not a durable or
   shared record.

```mermaid
flowchart TB
    subgraph Context[Context available to the agent]
        R["Project record<br/>Shared, version-controlled files"]
        G["Agent guidance<br/>Instructions and pointers"]
        C["Local context<br/>Temporary session information"]
    end

    R --> A["Agent work and validation"]
    G --> A
    C --> A
    H["Human-defined task"] --> A
    A --> V["Human review of changes and evidence"]
    V --> U["Update the project record<br/>Progress, evidence, and next action"]

    classDef record fill:#DBEAFE,stroke:#2563EB,color:#111827
    classDef guidance fill:#EDE9FE,stroke:#7C3AED,color:#111827
    classDef local fill:#F3F4F6,stroke:#4B5563,color:#111827
    classDef agent fill:#DCFCE7,stroke:#16A34A,color:#111827
    classDef human fill:#FEF3C7,stroke:#D97706,color:#111827

    class R,U record
    class G guidance
    class C local
    class A agent
    class H,V human
```

**Figure 2.** Read from top to bottom: the agent uses three sources of context to
perform a human-defined task. Review and record updates prepare the next session.
The final update goes into the same project record shown at the top.

### Project Record

The `docs/` directory is the tool-neutral project record. Its files separate
stable project knowledge from changing plans and findings:

| Path | Purpose | Allowed content | Forbidden content | Owner | Update trigger |
| --- | --- | --- | --- | --- | --- |
| `docs/architecture.md` | Component map | Interfaces, boundaries, data flow | Task narration | Technical lead or designated maintainer | Architecture changes |
| `docs/knowledge/` | Reusable procedures | Reviewed runbooks and explanations | Raw chat logs | Procedure owner | A practice becomes reusable |
| `docs/findings/` | Durable conclusions | Supported observations and links to evidence | Unverified claims | Research owner | Review supports a conclusion |
| `docs/history/` | Archived dated records | Superseded progress notes and handoffs with their original context | The current task state | Task owner | Dated material no longer needed to act |
| `docs/hubs/` | Topic entry points | Current state and links to records for one research thread | Copies of plans, findings, or histories | Topic owner | A topic gains multiple related records |
| `docs/plans/` | Task state | Objectives, status, blockers, and validation evidence | Raw chat logs | Task owner | Plan state changes |
| `docs/rules/` | Shared constraints | Scientific, data-handling, and engineering rules | Tool-session notes | Maintainers | A constraint is adopted or revised |

When a workflow uses more than one model, record the routing rule with the task
plan or workflow: the task category, chosen model or capability tier, input and
tool requirements, acceptance checks, and when to escalate a task. For example,
a smaller model may handle a fixed-format extraction step, while a more capable
model investigates an ambiguous failure. Do not route by model size alone;
compare candidates on representative work using the same checks, latency, and
cost limits. Revisit the rule when the task, provider model catalog, or measured
quality changes. [OpenAI's model-selection guide](https://developers.openai.com/api/docs/guides/model-selection)
is one current provider reference for matching capabilities to workloads.

Keep each fact in one canonical file and link to it elsewhere. Use `README.md`
for setup and navigation, and use `docs/` for detailed project knowledge. This
keeps the record accessible to humans and agents without tying it to one tool's
memory format.

#### Plan → Development → Experiment → Finding → Summary

Use this cycle to carry a research topic across sessions. Each stage produces
evidence or a reviewed record that the next stage can use. A session may stop
partway through the cycle; record the unfinished stage and next action before
handing it off.

```mermaid
flowchart LR
    P["Plan<br/>Question and criteria"] -->|Accepted plan| D["Development<br/>Code and tests"]
    D -->|Checked implementation| E["Experiment<br/>Recorded runs"]
    E -->|Checked evidence and human review| F["Finding<br/>Supported conclusion"]
    F --> S["Summary<br/>Topic hub and next action"]
    S -.->|Next question| P
    E -.->|Bug or implementation gap| D
    P -.->|Existing tools suffice| E

    classDef plan fill:#DBEAFE,stroke:#2563EB,color:#111827
    classDef work fill:#DCFCE7,stroke:#16A34A,color:#111827
    classDef evidence fill:#EDE9FE,stroke:#7C3AED,color:#111827
    classDef summary fill:#FEF3C7,stroke:#D97706,color:#111827
    class P plan
    class D work
    class E,F evidence
    class S summary
```

**Figure 3. The research cycle.** Solid arrows show the main progression;
dashed arrows show reuse, rework, and the next cycle. Review the evidence before
accepting a finding. Refresh the summary at a handoff even when the work has not
reached a finding, recording the unfinished stage and any failed checks.

| Stage | Work | Durable output | Check before moving on |
| --- | --- | --- | --- |
| Plan | Read the topic hub and existing findings; define the question, scope, baseline, comparison, and acceptance criteria. | An accepted plan in `docs/plans/`, linked from the hub when one exists. | The responsible person accepts the question, method, and success criteria; unresolved scientific choices are explicit. |
| Development | Implement the code, tests, configurations, and analysis tools needed by the plan. | Reviewed changes with their revision and validation results linked from the plan. | Required software checks pass; remaining limitations are recorded. Passing tests alone does not establish a research result. |
| Experiment | Run the planned comparison or analysis using the checked implementation and recorded inputs. | Run records linking commands, resolved configurations, code and environment versions, input provenance, outputs, and execution status. | Outputs are available and checked for completeness; failures, deviations, and checks not run are recorded. |
| Finding | Interpret the checked outputs against the original question and comparison. | A reviewed finding in `docs/findings/` linking the plan, runs, and analysis. | The conclusion follows from the evidence, with its scope, uncertainty, and limitations preserved. |
| Summary | Reconcile the topic's current state and choose what happens next. | An updated topic hub, plus the plan's current status and next action. | The summary agrees with the linked records and distinguishes settled conclusions from open threads. |

Development may be unnecessary when existing tools already support the planned
experiment. A bounded engineering task, such as the duplicate-ID example
below, may need only regression tests and validation rather than a research
experiment. Record that distinction in its plan instead of inventing an
experiment or a scientific finding to fill every stage.

Keep the records connected in both directions: the plan names its runs and
findings; each run identifies the plan and implementation it tests; each finding
links its supporting runs and analysis; the hub points to the current plans and
findings. Use the experiment-record location already established by the project.
The hub summarizes the topic, while the plan owns task progress, run records own
execution details and measurements, and findings own the supported conclusions.
If a summary disagrees with its source, investigate the source and correct the
summary before using it to plan more work.

Use the [finding lifecycle](#finding-lifecycle) to review conclusions and
preserve corrections when later evidence changes them.

At each handoff, save run evidence first, update any supported finding, reconcile
the plan's status, and then refresh the hub if the topic's state changed. Update
the hub's owner and review date so a returning reader can identify who maintains
it and when its summary was checked. For a topic without a hub, keep the short
summary in its plan until multiple related records justify a hub.

The summary feeds the next plan: continue an open thread, propose a follow-up
experiment, revise the approach, or close the topic with its evidence and reason.
When returning after a long gap, start at the hub, read the linked current plan
and findings, and verify the relevant repository state and artifact availability
before resuming. Move dated narration to history when it obscures this current
state, preserving the evidence for rejected approaches and null results.

#### Plans and Experiment Records

A plan is the durable record for a task or investigation, from proposal through
completion or abandonment. Keep its objective, steps, status, progress, evidence,
open questions, and next action together in `docs/plans/`. Update that document
as work proceeds. A topic hub summarizes related tasks; the individual plan
remains authoritative for its own progress and acceptance criteria.

##### Task Plans

Use a status banner and an updated date on each plan. Choose from these statuses:

| Status      | Meaning                                                               |
| ----------- | --------------------------------------------------------------------- |
| PROPOSED    | Work is defined but has not started.                                  |
| IN PROGRESS | Work is underway, including validation or review.                     |
| BLOCKED     | Work cannot proceed until a named dependency or question is resolved. |
| COMPLETED   | Acceptance criteria, required checks, and review are satisfied.       |
| ABANDONED   | Work stopped without completion; record why and any useful results.   |
| SUPERSEDED  | Another plan replaces this one; link to its successor.                |

Update the plan at meaningful checkpoints. Distinguish facts from unresolved
questions, record validation evidence, and preserve stopped plans with their
reasons. On resumption, compare the plan with the current Git revision, working
tree, and linked experiment records.

##### Current State and Decision History

Long-lived projects accumulate dated progress notes, review rounds, superseded
approaches, and handoffs. Keeping all of that material in the live plan makes
the next action hard to find; deleting it can erase why a decision, conclusion,
or scope changed. Keep a short current-state record and a separate, clearly
labelled history when the project needs both.

The live plan should stand on its own: state the current objective or verdict,
link to the canonical evidence for important results, identify open questions,
and name the next check. Do not make a reader reconstruct the present state
from a diary of old sessions. A dated handoff should record the decision,
evidence locations, checks completed or not run, unresolved questions, and the
next action; it should link to the experiment record, finding, or source note
rather than duplicate it.

When dated material no longer helps someone act on the current task, move it to
`docs/history/` and link to it from the current plan. Preserve its substantive
text and original date. Rebase relative links when its directory changes, then
check each moved link: a link to the old file does not automatically follow a
heading to its new location. If an old note needs correction, append a dated
correction or a pointer to the newer record rather than silently rewriting its
conclusion.

Choose the maintenance operation that matches the problem:

- **Rotate dated material:** keep the objective, acceptance criteria, current
  rationale, open questions, and next action in the live plan. Move dated
  progress and review rounds to a named history file, recording the source
  path, source revision, original dates, and move date. Link the history from
  the plan and refresh the hub summary.
- **Merge related records:** create a topic document with a current summary
  and separately labelled original records. Preserve their dates, verdicts,
  limitations, and evidence links. Record which source paths and revisions
  contributed each part; explain any changed heading levels. Mark contradictory
  conclusions for review rather than choosing one silently.
- **Retire a record:** first obtain the responsible person's approval and ensure
  the source is committed with no unrecorded edits. Move open consequences to
  an active plan. In a history index or successor, record the retired title,
  status, path, commit containing it, verdict, evidence links, and reason for
  retirement before removing the source. Preserve rejected approaches and null
  results with the conditions and reasons that matter for future work.

For every operation, search for inbound links and update live references,
including the hub's record list. External links cannot be repointed, so retain
a short redirect note when that compatibility matters. Rebase moved relative
links and check heading anchors, including duplicate headings after a merge.
Compare the destination with the source revision: account for every moved
section and review changes beyond links and declared heading adjustments.
Check that the live summary still names the verdict, evidence, limitations,
and next action. Report missing evidence or unresolved discrepancies before
calling the operation complete.

This organization is optional. A small project may need only its current plan
and Git history. Add `docs/history/` when dated context repeatedly obscures the
current task, not as a routine place to store unreviewed agent transcripts.

##### Topic Hubs

When one research question spans several plans, findings, experiments, or
archived decisions, add one topic hub at `docs/hubs/<topic>.md`. The hub is the
starting point for a person or fresh agent session: it gives the topic's scope,
current state, important supported result, open threads, next action, and links
to every live plan and finding. It is an index and a short current summary, not
a second copy of the underlying records.

```mermaid
flowchart TB
    R["Project README<br/>Find a topic"] --> H["Topic hub<br/>Current summary, owner, and next action"]
    H --> P["Plans<br/>Task progress and acceptance criteria"]
    H --> F["Findings<br/>Reviewed conclusions and limitations"]
    H --> A["History<br/>Dated decisions and original context"]
    P --> C["Versioned implementation<br/>Code, tests, and configuration"]
    P --> E["Run records<br/>Execution details and measurements"]
    F --> E
    E --> C
    E --> O["Stored artifacts<br/>Inputs, outputs, and analysis"]

    classDef entry fill:#FEF3C7,stroke:#D97706,color:#111827
    classDef record fill:#DBEAFE,stroke:#2563EB,color:#111827
    classDef evidence fill:#EDE9FE,stroke:#7C3AED,color:#111827
    classDef history fill:#F3F4F6,stroke:#4B5563,color:#111827
    class R,H entry
    class P,C record
    class F,E,O evidence
    class A history
```

**Figure 4. Follow a topic back to its evidence.** Arrows represent links or
recorded references, rather than execution order. Each record owns the details
named in its box; the hub holds the current summary. On resumption, follow the
relevant references and check that required artifacts remain accessible.
Artifact storage follows the project's existing layout.

For example, a hub for duplicate sample IDs might contain:

```markdown
# Duplicate sample IDs

- Owner: <person responsible for this topic>.
- Summary reviewed: <YYYY-MM-DD and reviewer>.
- Next review: <agreed date for an active topic, or event trigger>.

## Current state

- Status: <active, blocked, settled, or superseded>.
- Current conclusion: <brief, evidence-bounded verdict linked to a finding>.
- Next action: <one concrete check, or none>.

## Open threads

- <question or blocker, owner, and link to its plan>.

## Records

- Plans: [duplicate-ID validation](../plans/duplicate-sample-ids.md).
- Findings: <link when a supported finding exists>.
- History: <link to an archived handoff or superseded record, if useful>.
```

Update the hub when a linked record changes the topic's current state. When a
thread closes, replace its open-thread entry with a concise settled verdict and
a link to the supporting record. Keep the record list complete, but do not turn
the hub into a dated log: move dated narration to the plan or history. Link the
hub from the project `README.md` when a topic is important enough that a new
contributor needs to find it before choosing work.

##### Finding Lifecycle

Keep each finding narrow enough to check against named evidence. Use this
template in `docs/findings/<topic>.md`, replacing the placeholders with verified
records before accepting the conclusion:

```markdown
# Finding: <question answered>

- Status: <DRAFT, REVIEWED, UNDER REVIEW, SUPERSEDED, or WITHDRAWN>.
- Owner: <person responsible for the finding>.
- Reviewed: <YYYY-MM-DD and reviewer, or pending>.
- Plan: <link to the originating question and comparison>.
- Conclusion: <bounded interpretation of the checked results>.
- Evidence: <run IDs, analysis revision, and exact output fields or tables>.
- Conditions: <dataset version, method, baseline, and metric definition>.
- Limitations: <uncertainty, missing checks, and scope of generalization>.
- Correction or successor: <dated reason and link, or none>.
```

A DRAFT becomes REVIEWED after the responsible person checks the evidence and
scope. A null or negative result can be REVIEWED when the evidence supports
that bounded conclusion. An incomplete or failed run supports a statement
about the observed failure, not a conclusion that the research idea cannot work.

Mark a finding UNDER REVIEW when a bug, changed input, or conflicting evidence
calls it into question; flag the affected hub summary at the same time. Record
the question and assign its investigation to a plan. After review, restore
REVIEWED with a dated explanation, mark SUPERSEDED with a successor link, or
mark WITHDRAWN when the conclusion should no longer be used. Preserve the
original conditions and correction history. A later dataset does not by itself
invalidate an earlier finding about a different, explicitly recorded dataset.

##### Resolving Plan Conflicts

A conflict occurs when people or agents working on the same plan propose
incompatible requirements, interpretations, implementation choices, or claims
about what the repository evidence shows. Do not let the most recent edit, the
loudest contributor, or agreement between models decide it. Mark the plan
**BLOCKED** when the disagreement affects the next action, and pause writes to
the shared plan and affected files while it is resolved. Read-only investigation
that can narrow the disagreement may continue if its scope is explicit.

Record the competing positions, the exact decision in dispute, the supporting
evidence and its location, the affected files or experiments, and the decision
owner. The owner should choose a resolution based on project requirements and
evidence: retain the current plan, revise its objective or acceptance criteria,
or split independent alternatives into separate plans or branches. Do not merge
competing implementations merely to remove a conflict; compare them against the
same stated checks first.

After the decision, record its rationale and evidence in the canonical plan,
update the status and instructions, and point every contributor to that version
before implementation resumes. Keep the rejected alternative and its useful
evidence in the record when it could prevent the conflict from recurring. A
scientific disagreement remains an open question until the responsible person
or supported project record resolves it.

##### Experiment Records

Use a version-controlled configuration file as the main description of a run.
It should capture parameters, command-line options, random seeds, and other
settings needed to repeat the experiment. The experiment record should link that
configuration to the code and environment versions, input-data provenance, run
status, and output location.

Keep raw results outside `docs/` and usually outside the Git repository. They may
live in an artifact store, experiment-tracking system, or other remote service;
record a stable path or identifier without storing credentials.

Before relying on an old finding, check that its required inputs, outputs, and
analysis remain accessible and correspond to the recorded versions or checksums
where available. Record the check date and any missing artifacts in the linked
plan or finding; distinguish evidence that cannot currently be rechecked from
evidence shown to be wrong. Assign recovery work and flag the hub's limitation
when the missing material affects its conclusion or next action. Follow
[Research Data and Run Outputs](02_Project_Structure.md#research-data-and-run-outputs)
for durable storage rather than treating an output path as a preservation plan.

Do not pass complete raw datasets, logs, or result collections directly to an
LLM. Build version-controlled tools or scripts that load, validate, and
summarize the raw outputs as a researcher would. Humans and agents can then work
from the same compact summaries, metrics, and figures. Provide only the minimal
diagnostic excerpts needed for a specific task while the complete raw results
remain in their documented storage location.

```mermaid
flowchart TB
    subgraph Inputs[Recorded experiment inputs]
        C["Version-controlled configuration"]
        P["Code and environment versions<br/>Input-data provenance"]
    end

    C --> E["Run the experiment"]
    P --> E
    E --> R["Raw results<br/>Local or remote storage outside docs/"]
    R --> S["Analyze with version-controlled scripts"]
    S --> M["Compact summaries, metrics, and figures"]
    M --> H["Human analysis and review<br/>With agent assistance as needed"]
    H --> F["Record supported findings<br/>Link to results and analysis"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#111827
    classDef compute fill:#DCFCE7,stroke:#16A34A,color:#111827
    classDef raw fill:#F3F4F6,stroke:#4B5563,color:#111827
    classDef analysis fill:#CFFAFE,stroke:#0891B2,color:#111827
    classDef evidence fill:#EDE9FE,stroke:#7C3AED,color:#111827
    classDef human fill:#FEF3C7,stroke:#D97706,color:#111827
    classDef finding fill:#D1FAE5,stroke:#059669,color:#111827

    class C,P input
    class E compute
    class R raw
    class S analysis
    class M evidence
    class H human
    class F finding
```

**Figure 5.** Read from top to bottom: recorded inputs define the run, and scripts
turn stored outputs into compact evidence for analysis and review. Raw results
remain in their storage location; supported findings enter the project record.

### Agent Guidance

Agent guidance tells an LLM agent where to find the project record and how to
operate. Each LLM-agent tool may have a preferred instruction file. Use that file
as a thin entry point containing information the LLM agent needs in nearly every
session. For Claude Code, this is `CLAUDE.md` or `.claude/CLAUDE.md`; Codex uses
`AGENTS.md`; GitHub Copilot can use `.github/copilot-instructions.md`. Other
LLM-agent tools may use another format.

| Tool           | Repository entry point                 | More specific guidance                              |
| -------------- | -------------------------------------- | --------------------------------------------------- |
| Claude Code    | `CLAUDE.md` or `.claude/CLAUDE.md` | Nested `CLAUDE.md` files and `.claude/rules/`    |
| Codex          | `AGENTS.md`                          | Nested `AGENTS.md` or `AGENTS.override.md` files |
| GitHub Copilot | `.github/copilot-instructions.md`    | `.github/instructions/*.instructions.md`          |

Claude Code and Codex both combine instructions according to their own discovery
rules. Do not assume that nesting, precedence, or import syntax is identical.
Verify the behavior in the tool's current documentation.

The entry point should directly state:

- the project's purpose and main scientific task; and
- a small set of universal workflow rules for agents.

For the following information, the entry point may either provide a concise
summary or point to the canonical file or directory:

- project documentation;
- the supported environment and routine validation commands;
- important architectural boundaries; and
- locations and policies for data, configurations, and results.

Keep detailed or frequently changing information in the shared project record.
The entry point should tell the agent where the authoritative information lives
and when to read it, rather than duplicate it.

#### Scoped Instructions

Use scoped instructions only for language-, directory-, or task-specific rules.
Claude Code uses `.claude/rules/`; Codex uses nested `AGENTS.md` files and
`AGENTS.override.md`. Keep shared constraints in `docs/rules/` and make scoped
files point to them. Codex `.rules` files control command permissions and are not
substitutes for project knowledge.

#### Configure Subagents by Role

A subagent is a separate agent thread that the main session delegates a bounded
task to. Both Codex and Claude Code let a project define named subagent roles in
version-controlled files and give each role its own model and reasoning effort.

A useful starting pattern is to reserve a more capable model and higher
reasoning effort for judgment-heavy work such as planning, architecture, and
audit, then give a faster, lower-cost model a bounded implementation task with
explicit checks. This is a routing heuristic, not a guarantee: compare both
roles on representative tasks and move work to the stronger model when the
worker misses requirements or cannot complete the checks. Record the routing
rule you settle on with the task plan, as described in
[Project Record](#project-record).

| Agent       | Project roles       | User roles            | Role file format               |
| ----------- | ------------------- | --------------------- | ------------------------------ |
| Codex       | `.codex/agents/`    | `~/.codex/agents/`    | TOML                           |
| Claude Code | `.claude/agents/`   | `~/.claude/agents/`   | Markdown with YAML frontmatter |

Check the current documentation for model names, supported reasoning levels, and
configuration fields before adapting the examples below. Both products change
these frequently.

##### Codex Subagent Roles

The following current Codex example sets a lower-cost default for spawned
agents, then overrides it for a read-only reasoning role. See the
[Codex subagent documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents).

In `.codex/config.toml`:

```toml
[agents]
enabled = true
max_concurrent_threads_per_session = 4
default_subagent_model = "gpt-5.6-terra"
default_subagent_reasoning_effort = "medium"
```

In `.codex/agents/reasoner.toml`:

```toml
name = "reasoner"
description = "Read-only planner, designer, and auditor for consequential or ambiguous changes."
model = "gpt-5.6"
model_reasoning_effort = "high"
sandbox_mode = "read-only"
developer_instructions = """
Inspect the repository evidence before proposing a plan, design, or audit finding.
State assumptions, risks, affected files, acceptance checks, and unresolved questions.
Do not edit files. Return a concise recommendation with file references.
"""
```

In `.codex/agents/worker.toml`:

```toml
name = "worker"
description = "Implementation agent for an accepted, bounded plan with explicit checks."
model = "gpt-5.6-terra"
model_reasoning_effort = "medium"
sandbox_mode = "workspace-write"
developer_instructions = """
Implement only the accepted plan. Preserve unrelated changes and do not expand scope.
Run the specified checks, inspect the final diff, and report observed results.
Stop and return the blocker if the plan conflicts with repository evidence.
"""
```

Each custom-agent file must define `name`, `description`, and
`developer_instructions`; `model`, `model_reasoning_effort`, and `sandbox_mode`
specialize the role. If neither the role nor the global `[agents]` table selects
a model or reasoning effort, the subagent inherits those settings from its
parent. An explicit model or effort requested when spawning an agent can
override the corresponding global default, while values in the selected custom
agent file take precedence.

##### Claude Code Subagent Roles

Claude Code stores each role as one Markdown file whose YAML frontmatter
configures the role and whose body is the role's system prompt. Only `name` and
`description` are required; `model`, `effort`, `tools`, and `disallowedTools`
specialize the role. The `model` field accepts an alias such as `opus`,
`sonnet`, or `haiku`, a full model identifier, or `inherit` to reuse the main
conversation's model. The `effort` field accepts `low`, `medium`, `high`,
`xhigh`, or `max`. See the
[Claude Code subagent documentation](https://code.claude.com/docs/en/sub-agents).

In `.claude/agents/reasoner.md`:

```markdown
---
name: reasoner
description: Read-only planner, designer, and auditor for consequential or ambiguous changes.
model: opus
effort: high
tools: Read, Grep, Glob
---

Inspect the repository evidence before proposing a plan, design, or audit finding.
State assumptions, risks, affected files, acceptance checks, and unresolved questions.
Return a concise recommendation with file references.
```

In `.claude/agents/worker.md`:

```markdown
---
name: worker
description: Implementation agent for an accepted, bounded plan with explicit checks.
model: sonnet
effort: medium
disallowedTools: WebFetch, WebSearch
---

Implement only the accepted plan. Preserve unrelated changes and do not expand scope.
Run the specified checks, inspect the final diff, and report observed results.
Stop and return the blocker if the plan conflicts with repository evidence.
```

Claude Code has no per-role sandbox field equivalent to Codex `sandbox_mode`.
Make a role read-only through its tool list instead: `tools` is an allowlist and
`disallowedTools` is a denylist, and omitting both inherits the session's tools.
The `reasoner` role above cannot edit files because its allowlist excludes
`Edit`, `Write`, and `Bash`. Use `permissionMode` and the session permission
settings for the remaining approval behavior.

To make a cheaper model the default for every subagent that does not set
`model`, set `CLAUDE_CODE_SUBAGENT_MODEL` in `.claude/settings.json`:

```json
{
  "env": {
    "CLAUDE_CODE_SUBAGENT_MODEL": "sonnet"
  }
}
```

A subagent's model resolves in this order: the model requested when the agent is
spawned, then the role file's `model` field, then
`CLAUDE_CODE_SUBAGENT_MODEL`, then the main conversation's model.

For the plan-versus-implement split alone, the built-in `opusplan` model
setting is a smaller alternative to custom roles: it uses Opus in plan mode and
switches to Sonnet for execution. Select it with `/model opusplan`. Custom roles
are still needed when a role also requires its own tool restrictions, system
prompt, or audit step.

##### Using the Roles

Use the roles in stages rather than asking both to edit concurrently:

```text
Have reasoner inspect the task and return a read-only plan with risks and checks.
After I accept the plan, assign each independent, bounded work package to a
worker with a matching role, such as implementation, testing, documentation, or
data review. Give each role only the model, tools, and permissions it needs.
Then have reasoner audit the combined result against the accepted plan and
report findings without editing files.
```

```mermaid
flowchart TB
    T["Task and acceptance criteria"] --> R1["Reasoner: plan or design<br/>More capable model<br/>Read-only"]
    R1 --> H1["Human accepts the plan"]
    H1 --> P["Independent, bounded<br/>role-specific work packages"]
    P --> W1["Implementation worker<br/>Lower-cost coding model<br/>Workspace write"]
    P --> W2["Test worker<br/>Lower-cost validation model<br/>Tests and diagnostics"]
    P --> WN["Other specialist<br/>Documentation, data, or tooling<br/>Task-matched tools"]
    W1 --> V["Combined result and deterministic checks<br/>Tests, lint, types, and diff"]
    W2 --> V
    WN --> V
    V --> R2["Reasoner: audit<br/>More capable model<br/>Read-only"]
    R2 --> H2{"Human decision"}
    H2 -->|Accept| D["Hand off or merge"]
    H2 -->|Revise| P

    classDef task fill:#DBEAFE,stroke:#2563EB,color:#111827
    classDef reasoner fill:#EDE9FE,stroke:#7C3AED,color:#111827
    classDef human fill:#FEF3C7,stroke:#D97706,color:#111827
    classDef implementation fill:#DCFCE7,stroke:#16A34A,color:#111827
    classDef testing fill:#FFE4E6,stroke:#E11D48,color:#111827
    classDef specialist fill:#FCE7F3,stroke:#C026D3,color:#111827
    classDef checks fill:#CFFAFE,stroke:#0891B2,color:#111827
    classDef outcome fill:#F3F4F6,stroke:#4B5563,color:#111827

    class T,P task
    class R1,R2 reasoner
    class H1,H2 human
    class W1 implementation
    class W2 testing
    class WN specialist
    class V checks
    class D outcome
```

**Figure 6.** A staged subagent workflow routes planning, design, and audit to a
more capable read-only reasoner. One or more lower-cost workers implement
independent, bounded parts of the accepted plan before their results are
combined. Each worker can have a different role, model, tool set, and permission
scope. Deterministic checks and a human decision gate each revision or handoff.

Keep the worker's task narrow enough that tests, linting, type checks, or another
observable acceptance check can detect mistakes. Use parallel subagents first
for independent, read-heavy work; simultaneous write-heavy agents can create
conflicts and coordination overhead. Each subagent performs its own model and
tool work, so adding agents can increase total token use even when the worker's
model is cheaper.

Choose the coordination pattern to fit the dependency and write-conflict risk,
rather than using subagents by default:

| Pattern | Use when | Avoid when | Example |
| --- | --- | --- | --- |
| Orchestrator-workers | Planning precedes independent implementation | The task is tiny or strictly sequential | Main agent plans; workers implement bounded packages |
| Sequential pipeline | Each output is an input to the next step | Steps are independent | Specification → design → code → test |
| Parallel fan-out/gather | Investigation is independent and read-heavy | Concurrent writes would conflict | Repository audit or multi-file search |
| Generator-critic | Quality matters more than latency | Cost or latency is critical | Code or plan review |
| Hierarchical | A large task has separable sub-goals | The team or repository is small | Multi-module migration |

A subagent does not see the parent session's conversation history or the files
that session already read. It receives only its own instructions, the delegated
task, and the repository, so anything a role needs must be in the
version-controlled record or in the delegation prompt. This is the same
constraint as [Evidence-Based Resumption](#evidence-based-resumption), applied
within a single session.

#### Advisory and Enforced Rules

Instructions guide model behavior but do not enforce hard restrictions. Use the
runtime, operating system, sandbox, or continuous integration (CI) when an
action must be blocked. Use hooks or CI for deterministic checks, and keep
permissions narrow.

#### Security and Permissions

Use least privilege: give each role only the repository scope and commands
needed for its accepted work. Instructions are **soft guidance**. Sandboxes,
permission prompts, hooks, operating-system controls, and CI are **hard
enforcement** when correctly configured. A human still reviews consequential
actions and results.

| Role | Read | Write | Execute | Approval required |
| --- | --- | --- | --- | --- |
| Reasoner | Broad project evidence | None | Read-only tools | No, within its read scope |
| Worker | Task-scoped files | Task-scoped files | Allowed validation commands | Sometimes, for elevated or external actions |
| Human | All project resources in scope | All | All | — |
| CI or hook | Repository scope | Repository outputs | Fixed commands | — |

Treat this table as a policy model, not a claim about a particular client’s
defaults. Configure and test the actual sandbox, approval, hook, and CI rules in
the selected environment. Do not give a worker credentials, broad network
access, or permission to change unrelated project state merely because the task
is convenient to automate.

##### Hooks

A hook is a command or script configured to run at a specific event in an
agent's workflow, such as after a file edit or before a task ends. An instruction
asks the model to perform an action; a hook runs the configured action whenever
the supported event occurs. [Claude Code](https://code.claude.com/docs/en/hooks-guide)
and [GitHub Copilot CLI and cloud agent](https://docs.github.com/en/copilot/concepts/agents/hooks)
provide lifecycle hooks, although their event names, inputs, and failure behavior
differ. Verify the details in the current documentation for the client and
surface being configured.

Because **an LLM may overlook or misapply an instruction**, Claude Code can use
a hook to inject a short reminder into the model's context at session start or
prompt submission. This makes delivery of the reminder repeatable, but it does
not make the model's compliance deterministic. Both Claude Code and the
supported GitHub Copilot surfaces can run command hooks around lifecycle events.
For a machine-checkable requirement, use a command hook at the earliest
supported event to validate the proposed action or repository state and block
progress when the check fails. For example, a pre-action hook can reject an edit
to a protected file, while a pre-handoff hook can require a successful
validation command.

Claude Code also supports prompt- and agent-based hooks for checks that require
judgment. These create an additional LLM review step and can return feedback or
block an event, but they remain model-dependent. Prefer a deterministic command
hook when a script can express the rule, and use sandbox, permission, or
operating-system controls when the action itself must be impossible.

The Codex documentation linked in this section does not currently document an
equivalent repository lifecycle-hook interface. For Codex, keep guidance in
`AGENTS.md`, use command rules and sandbox permissions for tool access, and put
deterministic repository checks in explicit scripts or CI. Recheck the official
documentation before assuming this limitation applies to a later client version.

Hooks can:

- format or lint changed files after an edit;
- validate a configuration or data schema before an experiment starts;
- record a Git revision, configuration identifier, and output location for a
  run; or
- check that required tests and plan updates exist before a handoff.

Keep hooks fast, narrowly scoped, and safe to run more than once. Treat file
paths and other event data as untrusted input, and make failures return a clear
message. Use an explicit repository command or CI for expensive test suites and
external actions. A hook is automation, not a security boundary or a substitute
for human review.


#### Extra Coding Rules for LLM Agents

Include explicit rules for **flat logic** and **ownership** in the shared coding
guidance. These give reviewers concrete criteria for checking generated code:

- Prefer a visible sequence of meaningful steps, named intermediate results,
  and early exits over deep nesting, long call chains, or forwarding helpers.
  Preserve useful function boundaries rather than growing one large function.
- Identify which component owns each behavior, which functions may mutate data,
  and who must release resources. Extend the existing owner through its interface
  rather than duplicating logic or changing another component's internal state.

The [shared code-style example](../examples/agentic_coding/docs/rules/code-style.md#flat-logic-and-short-call-paths)
contains adaptable instructions for both concerns. Keep the detailed rules in
your project's canonical coding guide and have agent entry points refer to it.
Record the actual component responsibilities in `docs/architecture.md`; rules
explain how to respect ownership, while architecture identifies the owners.

### Local Context

Chat history and agent-local memory can make a session convenient to resume, but
they may be stale, incomplete, or machine-specific. They are caches, not a
reproducible project record.

Use local context for machine-specific commands, unconfirmed observations, and
personal preferences. Move shared knowledge, decisions, workarounds, and task
progress into the project record.

**Keep local context bounded and centered on the current task.** Provide the
relevant files, evidence, constraints, and acceptance checks, but do not fill
the session with unrelated history or source material. Split unrelated goals
into separate plans or requests so that each agent can work toward one
reviewable outcome.

When a session becomes long, compact its settled discussion into a short,
reviewed handoff. Record the objective, decisions, relevant paths, supporting
evidence, constraints, completed or failed checks, unresolved questions, and
next action; link to canonical records rather than copying transcripts, logs,
or datasets. Keep those originals available and verify the handoff against them
before making a consequential change. The task-plan update and handoff in the
workflow below provide places to keep that compact record.

#### Evidence-Based Resumption

Transcripts may be stale. Resume work from repository evidence:

```text
1. Read the topic hub, if one exists, then the current task plan and findings.
2. Inspect git status and the relevant diff.
3. Compare the repository with assumptions in the plan.
4. Report any mismatch before making changes.
```

For a reusable version with the Git history check and plan update, copy and
adapt the [Evidence-Based Resumption Checklist](../examples/agentic_coding/docs/plans/RESUMPTION_CHECKLIST.md)
into the target project's `docs/plans/` directory.

## Step-by-Step Setup

This walkthrough puts the preceding model into practice by preparing an existing
Python project for agent-assisted work. The goal is to let a fresh agent recover
the duplicate-ID task from repository files. It does not create the classifier
or install an agent client. The example paths below belong to the sample project,
not to this documentation repository.

The guide stores shared example documents under
`examples/agentic_coding/docs/`; in your project, the equivalent location is
`docs/`. The shared example folder contains `plans/` and `rules/`
directories. Create `findings/` and `knowledge/` in your project when needed.
It includes architecture and rules examples
plus a [sample duplicate-ID plan](../examples/agentic_coding/docs/plans/duplicate-sample-ids.md)
for this section's image-classifier task. Use the templates below to populate
the other directories as work proceeds.

### 1. Establish the Starting Point

Assume Git and an agent client are installed, and the Python project already has:

```text
sample-project/
├── README.md
├── pyproject.toml
├── uv.lock
├── src/project/dataset.py
└── tests/test_dataset.py
```

For this example, the project uses uv, declares pytest and Ruff as development
dependencies, and configures imports so its tests can import `project`. Its
`Dataset` constructor consumes manifest rows containing `sample_id`, `path`, and
`split`. Adapt these assumptions to your actual project before copying the files.

Open a terminal at the project root. The following commands work in Bash or
PowerShell. `uv sync --dev` installs the project's development environment; the
remaining commands record the starting revision, local changes, and test result.
See the [uv project guide](https://docs.astral.sh/uv/guides/projects/).

```bash
uv sync --dev
git rev-parse HEAD
git status --short
uv run pytest tests/test_dataset.py -q
```

Keep the actual output for the task record. If setup or tests fail, record the
failure and resolve it before attributing failures to the duplicate-ID change.

### 2. Write the Shared Knowledge and Rules

Create `docs/`, `docs/rules/`, `docs/plans/`, and `docs/knowledge/`
in your editor.
Create `docs/architecture.md` with the following starting content, checking each
statement against the code first:

```markdown
# Sample project architecture

- Purpose: train image classifiers from sample manifests.
- Input: manifest rows with sample_id, path, and split fields.
- Entry point: Dataset in src/project/dataset.py.
- Data flow: manifest rows → validation → dataset construction → image loading.
- Focused tests: tests/test_dataset.py.
- Environment and baseline setup: see ../README.md.
```

Create `docs/rules/data-validation.md` with the agreed task constraints:

```markdown
# Manifest validation rules

- Preserve the Dataset constructor and manifest schema for this task.
- Preserve row order and existing split assignments.
- Compare sample IDs as exact strings; do not normalize case or Unicode.
- Reject duplicates with one ValueError listing every duplicated ID once.
- Validate identifiers without reading image contents.
- Use synthetic manifest rows in tests; do not modify research datasets.
```

Exact string comparison is a deliberate choice for this example, not a universal
rule for sample identity. Settle the equivalent decision with the project owner
before implementation. Add links to these two files and the verified setup
commands from step 1 to the project's `README.md`.

### 3. Create the First Plan

Here, **duplicate sample IDs** means that multiple manifest rows share the same
`sample_id`; see the [sample project example](14_Programming_with_LLM_Agents.md#sample-project).
`duplicate-sample-ids.md` names the document tracking this task's plan, progress,
and validation results. It is not a dataset or a Python script.

Save the following template as `docs/plans/duplicate-sample-ids.md`. Replace its
angle-bracket placeholders with observed values; they are not example test
results. Record the revision, working-tree status, and test output from step 1,
and leave unperformed work marked as pending.

```markdown
# Plan: Reject duplicate sample IDs

> **Status:** PROPOSED
> **Updated:** <YYYY-MM-DD>

## Objective

Reject duplicate sample IDs before dataset construction without changing the
manifest schema.

## Established facts

- Validation begins in `src/project/dataset.py`.
- Constraints: [manifest validation rules](../rules/data-validation.md).
- Baseline revision: <git rev-parse HEAD output>.
- Baseline working tree: <git status --short output, or clean>.
- Baseline focused tests: <command, exit code, and observed summary>.

## Approach

- Report all duplicate IDs in one error.
- Do not read sample contents during manifest validation.

## Completed

- Shared architecture and rules created; baseline recorded above.

## Progress

- Regression test and implementation pending; no fix has been verified.

## Next checks

1. Add a duplicate-ID regression test and confirm it fails for the intended reason.
2. Implement validation, then run `uv run pytest tests/test_dataset.py -q`.
3. Run `uv run pytest tests -q`.
4. Run `uv run ruff check src/project/dataset.py tests/test_dataset.py`.
5. Review the diff for changes to dataset splitting and image loading.

## Open questions

- None at setup; record any conflict between the rules and existing behavior.
```

If the baseline failed, record the blocker and next action in the plan. Add a
link to the plan from the project's `README.md` so a fresh session can find it.
Keep status and progress in the plan itself.

### 4. Connect the Agent to the Record

For Codex, save the following template as `AGENTS.md` at the project root. For
Claude Code, save it as `CLAUDE.md`. If you use both, point them to the same
shared files. Merge with existing instructions instead of overwriting them. See the
[Codex instruction guide](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
and [Claude project-memory guide](https://code.claude.com/docs/en/memory).

```markdown
# Project context

This project trains image classifiers from sample manifests.

## Canonical knowledge

- Architecture and entry points: [docs/architecture.md](docs/architecture.md)
- Plans and their statuses: [docs/plans/](docs/plans/)
- Shared constraints: [manifest rules](docs/rules/data-validation.md)

## Environment and validation

- Use the uv project environment; setup is documented in README.md.
- Focused tests: `uv run pytest tests/test_dataset.py -q`
- Full tests: `uv run pytest tests -q`
- Lint for this task: `uv run ruff check src/project/dataset.py tests/test_dataset.py`

## Workflow

- Read the architecture, shared constraints, and relevant plan before editing.
- State assumptions and distinguish evidence from hypotheses.
- Make only changes required by the task.
- Do not commit, submit cluster jobs, or modify datasets unless requested.
```

The project record and agent entry point are now ready. Continue with
[An Agent-Assisted Task Example](#an-agent-assisted-task-example) to run and hand
off the duplicate-ID task.

## An Agent-Assisted Task Example

The following lifecycle keeps knowledge, rules, and plans synchronized.

### 1. Orient

Open a fresh agent session with the sample project root as its working directory.
Then send:

```text
Read the repository instructions, docs/architecture.md,
docs/rules/data-validation.md, and docs/plans/duplicate-sample-ids.md.
Inspect src/project/dataset.py, tests/test_dataset.py, and git status.
Summarize the duplicate-ID task, validation commands, and permitted changes.
If a topic hub exists, read it and the findings relevant to this task, and
compare its summary with the linked records.
Cite the files you read and flag any mismatch. Do not edit files yet.
```

Check the response against the files; a Markdown link alone is not evidence that
the agent read its target. Correct missing context before starting the task.
Review the client's active permissions as described under
[Advisory and Enforced Rules](#advisory-and-enforced-rules). This task needs local
code edits and tests using synthetic inputs.

### 2. Define

Convert the request into observable success criteria:

```text
Objective: reject duplicate sample IDs before dataset construction.

Constraints:
- Preserve the public Dataset constructor and manifest schema.
- Do not change dataset splitting.
- Report all duplicates in one error.
- Use the exact string comparison defined in docs/rules/data-validation.md.
- Do not read image contents during manifest validation.

Verification:
- A regression test fails before the fix and passes afterward.
- Focused and complete test suites pass.
- The final diff contains no unrelated changes.
```

Ambiguous scientific choices remain open questions until a person or repository
source resolves them.

### 3. Plan

For a multi-file or scientifically consequential task, enter Plan mode or ask
for a read-only plan. The plan should name files, risks, expected state changes,
and checks. Store the accepted plan when the work will span sessions or involve
other collaborators.

### 4. Implement

Make the smallest change that produces a testable result. After each meaningful
increment, inspect the diff and run the narrowest relevant check. Do not combine
a scientific change, dependency upgrade, and broad refactor into one increment.

After reviewing the plan, send:

```text
Implement the accepted duplicate-ID plan using the shared data-validation rules.
First add a regression test and run it to demonstrate the missing validation.
Confirm it fails for that reason, then implement the fix and run the checks in
the plan. Preserve unrelated changes. Update the plan with observed results,
including failures and checks you could not run. Leave changes uncommitted.
```

### 5. Validate

Validate software behavior and scientific meaning separately:

- tests, linting, types, error paths, and compatibility;
- data provenance, leakage, units, metrics, baselines, and interpretation.

The LLM agent must report observed command results rather than claiming a
command was run. Generated scientific explanations and chemical assignments
remain hypotheses until supported by repository evidence or an authoritative
source.

### 6. Update the Plan

Before ending the session, update the plan with the following information and
links to any experiment records:

- current status and what changed;
- steps followed or revised and why;
- validation that passed or failed;
- unresolved questions;
- working-tree or artifact locations; and
- the next concrete action.

Do not store ephemeral narration or the entire chat transcript. Preserve only
information another person or fresh session needs to continue correctly.

For research tasks, follow the
[research cycle](#plan--development--experiment--finding--summary): preserve run
records, review findings against their evidence, and update the topic hub after
reconciling the plan. Use [record maintenance](#maintain-the-research-record)
for the checks and ownership at each transition. For this engineering example,
record the verified validation behavior without claiming an effect on classifier
performance.

### 7. Hand Off

A useful handoff is short and evidence-based. Fill in this template from the
actual diff and command output; leave checks marked as not run when appropriate:

```text
Changed:
- src/project/dataset.py: <actual implementation change>.
- tests/test_dataset.py: <actual regression cases added>.

Verified:
- Focused tests: <command, exit code, and observed summary, or not run>.
- Full tests: <command, exit code, and observed summary, or not run>.
- Ruff: <command, exit code, and observed summary, or not run>.

Not verified:
- <remaining checks or unresolved questions, or none>.

Plan and repository:
- Git revision and working tree: <current revision and uncommitted changes>.
- docs/plans/duplicate-sample-ids.md: <status, evidence, and next action>.
```

Review the diff and actual test output. Keep the plan IN PROGRESS or BLOCKED if
verification or review is incomplete. Once reviewed and complete, mark the plan
COMPLETED and commit the reviewed code, tests, and records using the project's
normal Git workflow.

Start a fresh session and send:

```text
Read the repository instructions and docs/plans/duplicate-sample-ids.md.
If the task belongs to a topic hub, read that hub and its current findings too.
Compare the recorded progress and evidence with Git and the current
implementation. Report what was verified, what remains unresolved, and the next
action, citing evidence. Do not edit files.
```

The handoff works when the new session can recover the task and its evidence
without the previous chat. Fix missing or stale records if it cannot.

## Reusable Workflows

For repeated tasks, keep a version-controlled runbook and add a `SKILL.md`
wrapper for each supporting agent. The runbook remains readable by humans and
tools that do not load the skill.

| Agent       | Project skill location             | Explicit invocation                 |
| ----------- | ---------------------------------- | ----------------------------------- |
| Claude Code | `.claude/skills/<name>/SKILL.md` | `/<name>`                         |
| Codex       | `.agents/skills/<name>/SKILL.md` | `$<name>` or the `/skills` menu |

Skill discovery, invocation, and permissions remain tool-specific.

A research skill should specify:

- trigger conditions and inputs;
- authoritative project files and data sources;
- preconditions and steps;
- evidence required for each classification or conclusion;
- permissions, outputs, and plan updates; and
- validation and stopping conditions.

For the sample project, create `docs/knowledge/validate-manifest.md` after the
first task has established a procedure worth repeating:

```markdown
# Validate a manifest change

## Inputs

- The requested behavior and relevant plan in ../plans/ (named in the request).
- The current implementation in src/project/dataset.py (from repository root).
- The shared constraints in ../rules/data-validation.md.

## Procedure

1. Inspect the implementation, focused tests, and current Git diff.
2. Resolve conflicts with the shared constraints before editing.
3. Add synthetic regression cases and verify the intended failure.
4. Make the bounded fix; run the checks in the root agent instructions.
5. Review schema, row order, split assignments, and image-reading behavior.
6. Update the active plan with commands, exit codes, and observed results.

## Outputs and stopping conditions

- Produce a reviewable code/test diff and an updated plan.
- If a check fails or cannot run, record the blocker and mark the plan BLOCKED
  if work cannot proceed.
- Do not modify research datasets or start training as part of this procedure.
```

Paths in the procedure are resolved as stated; run its commands from the
repository root. Save this thin wrapper in
`.agents/skills/validate-manifest/SKILL.md` for Codex or
`.claude/skills/validate-manifest/SKILL.md` for Claude Code:

```markdown
---
name: validate-manifest
description: Use when implementing or reviewing sample-manifest validation changes.
---

# Validate a sample-manifest change

Read docs/knowledge/validate-manifest.md from the repository root and follow it.
Use the plan named in the request under docs/plans/ for task-specific inputs.
If no task is specified, ask for the intended validation change before editing.
Update the plan's status and evidence after the attempt, including failed
validation. Promote a conclusion to docs/findings/ only after the relevant
validation succeeds.
```

Invoke it with `$validate-manifest` in Codex or `/validate-manifest` in Claude
Code, followed by the requested change. Check that the agent reads the runbook
before acting. Keep permissions and invocation controls in the tool-specific
configuration. See
[Claude Code skills](https://code.claude.com/docs/en/slash-commands) and
[Codex skills](https://learn.chatgpt.com/docs/build-skills).

The example's legacy [`commands/`](../examples/agentic_coding/claude/commands/)
can be converted into thin skills that share the same runbook and scripts.

### Maintain the Research Record

Use this procedure at a handoff that changes a topic's state, when a topic
closes, after evidence is corrected, and before resuming after a long gap. The
topic owner maintains the hub and assigns unresolved checks to named people or
plans. If ownership changes, record the new owner in the hub. For an active
topic, agree on a review interval appropriate to its pace, such as monthly;
record the next review date in the hub. This is a project choice, not a deadline
that automatically changes a finding's validity.

1. **Check the evidence.** Identify the relevant run records and analysis
   revisions. Confirm that important artifacts are accessible and match their
   recorded identities; record failures and checks not performed.
2. **Review the findings.** Check the conclusion, conditions, and limitations
   against that evidence. Apply the [finding lifecycle](#finding-lifecycle)
   when support changes; retain the reason for a rejected approach or null
   result so it can inform later plans.
3. **Reconcile task state.** Update each affected plan's status, completed
   checks, blockers, uncommitted paths, and next action. A topic may be settled
   while a follow-up task remains open; describe that distinction explicitly.
4. **Refresh the topic summary.** Update the hub's verdict, open threads,
   settled decisions, record links, and next action from the checked sources.
   Record the review date, reviewer, and any unresolved limitation. A review
   date records what was checked, not a claim that every linked artifact was
   revalidated. For a topic without a hub, update its plan summary.
5. **Keep the record navigable.** Check the project README's topic links and
   the hub's coverage of live plans and findings. Use the
   [history procedures](#current-state-and-decision-history) when dated material
   obscures current work. Review changed links and the diff, then hand off the
   current cycle stage, pending checks, their owners, and the next action.

On resumption, a new contributor should be able to trace the hub's conclusion
to a finding, its runs and analysis, and the originating plan. If that chain is
incomplete, record the gap and investigate it before relying on the conclusion.

## Failure Modes and Recovery

Use a short, recorded recovery loop: stop the affected write, preserve the
evidence, determine the mismatch from the repository or CI, update the plan,
and resume only after the owner accepts the corrected next action.

| Failure mode | Symptom and detection | Recovery | Prevention |
| --- | --- | --- | --- |
| Agent edits the wrong file | Diff contains an out-of-scope path | Revert only the confirmed out-of-scope change; update the plan | Name permitted paths and review each diff |
| Plan drifts from code | Code or tests contradict a recorded assumption | Mark the plan BLOCKED or revise it before further implementation | Compare plan, Git state, and tests at checkpoints |
| Documentation becomes stale | Commands, paths, or status no longer match the repository | Correct the canonical record and link affected plans | Update documentation in the same reviewed change |
| Subagent contradicts the main agent | Incompatible claims or implementations | Pause shared writes; record positions and evidence; assign a decision owner | Give bounded tasks and require file-based evidence |
| Task is blocked | A dependency, missing decision, or failed prerequisite prevents progress | Mark BLOCKED with owner, evidence, and next action | Surface open questions during planning |
| Tests pass locally but fail in CI | CI result differs from local validation | Record both environments; reproduce the narrowest CI failure before changing code | Keep environment identity and CI commands in the plan |

Do not erase a failed attempt simply because a later change succeeds. Its
observed cause and recovery can prevent the next session from repeating it.

## Evaluation and Observability

Measure the workflow from its records, traces, and Git history before changing
roles, prompts, or automation. Counts alone do not establish quality: interpret
them with task scope, review outcomes, and the actual evidence.

| Measure | Practical definition | Evidence source |
| --- | --- | --- |
| Plan completion rate | Completed plans divided by plans started in a defined period | Plan status history |
| Rework rate | Reviewed tasks that need another implementation cycle | Plan revisions and review records |
| Blocked duration | Time from BLOCKED to a recorded resolution | Plan timestamps |
| Context tokens per task | Context used for one task, where the client exposes it | Client traces or logs |
| Cost per task | Attributed model and tool cost for one task | Provider usage records or traces |
| Review latency | Time from handoff to recorded human decision | Review and plan timestamps |
| Escaped defects | Defects found after a task was accepted | Issues, CI, and incident records |

Choose a stable reporting period and keep definitions unchanged long enough to
compare results. Do not collect prompts, source code, or credentials in shared
logs unless the project’s data policy explicitly permits it.

## System Audit

Audit the same layers regardless of which LLM agent is used:

| Layer        | Question to answer                                                                     |
| ------------ | -------------------------------------------------------------------------------------- |
| Instructions | Which repository and user instruction files were loaded, in what order?                |
| Knowledge    | Does every required fact resolve to a current, shared source?                          |
| Plans        | Can a new human or agent identify each task's status, goal, evidence, and next action? |
| Topic hubs   | Does each current summary agree with its linked plans and findings, with an owner and review date? |
| Evidence     | Are the runs and analysis behind each finding still identifiable and accessible? |
| Skills       | Which reusable workflows are discoverable, and are their inputs and outputs explicit?  |
| Subagents    | Which roles exist, and which model, effort, and tools does each one use?               |
| Permissions  | Which actions are allowed, prompted, sandboxed, or forbidden?                          |
| Automation   | Which hooks, scripts, and CI checks can change or validate work?                       |
| Tools        | Which external services, environments, and data stores are available?                  |

Use the tool's own inspection features for the implementation details:

| Concern                       | Claude Code                    | Codex                                                                                              |
| ----------------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------- |
| Instructions and local memory | Inspect with `/memory`        | Check the applicable `AGENTS.md` chain; inspect local memories with `/memories` where supported |
| Skills                        | Inspect with `/skills`        | Inspect with `/skills` or explicitly invoke `$<skill-name>`                                     |
| Subagent roles                | Review `.claude/agents/` and `~/.claude/agents/`, plus any subagent model default in settings | Review `.codex/agents/` and `~/.codex/agents/`, plus the `[agents]` table in the Codex configuration |
| Permissions                   | Inspect with `/permissions`   | Review sandbox and approval settings, plus any applicable `.rules` files                          |
| Configuration                 | Use `/doctor` and `/status` | Review the active Codex client configuration and repository instructions                           |

For the sample project, use the fresh-session check in setup step 6 as the first
audit: can the agent locate the duplicate-ID plan, explain exact string matching,
and identify the actual test evidence? If you add the skill, also verify that its
wrapper resolves to `docs/knowledge/validate-manifest.md`.

Assign the topic owner to run [record maintenance](#maintain-the-research-record)
at the agreed interval and event triggers. During the broader system audit:

- remove stale or duplicated knowledge;
- promote useful local memory into version-controlled documentation;
- mark stopped plans ABANDONED or SUPERSEDED and record the reason;
- verify that documented commands still run;
- test permission rules and hooks in a safe environment;
- review skills for excessive permissions and stale paths;
- recheck subagent roles against the current model catalog and configuration
  fields, and confirm that each role still passes its acceptance checks; and
- confirm that experiment records still identify their code, data, and
  environment.

For tool-specific diagnostics, see the
[Claude Code configuration debugging guide](https://code.claude.com/docs/en/debug-your-config)
and the [Codex `AGENTS.md` guide](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

## Non-Goals and Adoption Path

This workflow is not a replacement for an issue tracker, fully autonomous coding
without review, or CI/CD. It provides a durable record and decision gates around
agent-assisted work; projects still need their own ownership, release, security,
and data-governance processes.

Adopt it incrementally:

1. **Day 1:** Create `docs/plans/`, add a small Project Record, and establish
   basic Agent Guidance.
2. **Week 1:** Add bounded subagent roles and human review gates to selected
   tasks.
3. **Month 1:** Add tested hooks or CI enforcement and review the observability
   measures above.

Keep only practices that improve an observed project need. A solo, low-risk task
may need only a plan and review, while a multi-contributor research codebase may
need the full set of controls.

## What to Ask an LLM AGNET

Avoid: “Set up an agent workflow for this project.”

Ask instead:

```text
Inspect the repository's instructions, documentation, environment, tests, task
records, and the current working state. Report which durable knowledge, rules,
plans, findings, and validation procedures already exist; identify gaps that
would prevent a later agent session from safely resuming work; and propose a
small ordered setup plan. Keep established facts separate from assumptions and
open questions. Do not create instruction files, alter permissions, configure
hooks, or edit project records until I approve the plan.
```

For a single task, use the more specific prompts in [Programming with LLM
Agents](14_Programming_with_LLM_Agents.md#what-to-ask-an-llm-agnet) and the relevant
technical guide section.

## Further Reading

### Codex

- [Codex `AGENTS.md`](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
- [Codex subagents and custom agents](https://learn.chatgpt.com/docs/agent-configuration/subagents)
- [Codex skills](https://learn.chatgpt.com/docs/build-skills)
- [Codex memories](https://learn.chatgpt.com/docs/customization/memories)
- [Codex command rules](https://learn.chatgpt.com/docs/agent-configuration/rules)
- [OpenAI model-selection guide](https://developers.openai.com/api/docs/guides/model-selection)

### Claude Code

- [How Claude remembers a project](https://code.claude.com/docs/en/memory)
- [Extend Claude Code](https://code.claude.com/docs/en/features-overview)
- [Explore the `.claude` directory](https://code.claude.com/docs/en/claude-directory)
- [Configure permissions](https://code.claude.com/docs/en/permissions)
- [Automate workflows with hooks](https://code.claude.com/docs/en/hooks-guide)
- [Extend Claude with skills](https://code.claude.com/docs/en/slash-commands)
- [Delegate work to subagents](https://code.claude.com/docs/en/sub-agents)
- [Configure models and reasoning effort](https://code.claude.com/docs/en/model-config)
- [Manage Claude Code sessions](https://code.claude.com/docs/en/sessions)
- [Debug Claude Code configuration](https://code.claude.com/docs/en/debug-your-config)

### Research Background

The workflow in this section is a hand-maintained, static one: the knowledge
files, plans, and skills are written ahead of time and reused. The papers below
give the vocabulary for that choice and for the alternatives. Links were checked
in September 2026.

- Ling Yue et al., [From Static Templates to Dynamic Runtime Graphs: A Survey of
  Workflow Optimization for LLM Agents](https://arxiv.org/abs/2603.22386),
  arXiv:2603.22386, 2026 — treats agent workflows as computation graphs and
  organizes the literature by when the structure is fixed (before deployment
  versus during a run), what part of the workflow is optimized, and which
  signals guide the optimization. Read it to place the static setup described
  here against automatically generated or revised workflows.
- Shunyu Yao et al., [ReAct: Synergizing Reasoning and Acting in Language
  Models](https://arxiv.org/abs/2210.03629), ICLR 2023 — interleaves reasoning
  steps with tool calls so the model can check its own plan against an external
  source. This is the loop behind the orient-and-validate steps in the task
  example above.
- Noah Shinn et al., [Reflexion: Language Agents with Verbal Reinforcement
  Learning](https://arxiv.org/abs/2303.11366), NeurIPS 2023 — feeds a written
  summary of a failed attempt back as context for the next attempt, with no
  weight updates. It is the research version of what the plan file does when it
  records what was tried and why it failed.
- Shunyu Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large
  Language Models](https://arxiv.org/abs/2305.10601), NeurIPS 2023 — explores
  several candidate reasoning paths and backtracks instead of committing to the
  first one. Useful background for why a plan should list open questions and
  rejected approaches rather than a single line of attack.
- Asaf Yehudai et al., [Survey on Evaluation of LLM-based
  Agents](https://arxiv.org/abs/2503.16416), Findings of ACL 2026 — surveys how
  agent planning, tool use, and memory are measured, and where the benchmarks
  are still weak (cost, safety, robustness). Read it before trusting a reported
  agent capability when deciding how much of a task to delegate.
