# Project context

Use this example for agent-assisted proofs of algorithm correctness,
termination, convergence, complexity, approximation guarantees, or equivalence.
Before adoption, set the project paths, Python environment, optional formal
prover, and human reviewers. Create or link the project records below as needed.

## Canonical knowledge

Follow the [proof runbook](docs/knowledge/proof-cycle.md) for the authorized
stage, checks by claim type, record templates, and stopping conditions.

- Keep notation and standing assumptions in `docs/math/notation.md`.
- Freeze pseudocode, update rules, stopping criteria, and schedules in
  `docs/math/algorithm.md` or a dedicated section of `docs/math/notation.md`.
- Track lemma dependencies in a directed acyclic graph (DAG) with statuses in
  `docs/plans/proof-dag.md`.
- Store lemma records and frozen proofs in `docs/findings/proofs/`.

## Proof rules

- **Explore.** Propose conjectures, assumptions, potential functions, and
  proof strategies. Search for counterexamples. Keep proposals separate from
  accepted results and leave frozen records unchanged.
- **Prove.** Read the human-approved notation, assumptions, algorithm, and
  DAG. Draft one lemma at a time once all its dependencies are `FROZEN`.
  Cite only their statements and conditions, and record their revisions.
  Declare explicit constants or the parameters hidden in asymptotic bounds.
  If the proof requires a change to the claim, assumptions, definitions, or
  algorithm, mark the lemma `BLOCKED` and seek human approval.
- **Audit.** Delegate an independent, read-only line-by-line review of each
  draft. Before accepting the main theorem, also audit how the lemmas fit
  together and whether the result answers the original question for the
  frozen algorithm. During review-only work, report proposed changes without
  editing records.
- Move a `DRAFT` to `VERIFIED` only after the required checks and audits.
  Require human approval to mark it `FROZEN` in its proof record and the
  DAG. If a result is in doubt or a cited revision changes, suspend use
  of every affected result and all direct and indirect dependents until
  revalidated.
- Never invent citations, theorem hypotheses, algebraic steps, check results,
  or human approval. Mark unverified external claims with a descriptive
  HTML `TODO` comment.

## Environment and validation

- Document the project's Python environment and optional prover toolchain
  before running checks. Use `scripts/verify_lemmas/` for applicable symbolic
  checks, numerical searches, and adversarial algorithm runs. Explain any
  Layer 1 `N/A` in the lemma record.
- Record the command, environment, seed when applicable, exit code, and
  observed result. A numerical `PASS` leaves the proof obligation open.
  Treat a numerical violation as a `SUSPECTED_COUNTEREXAMPLE` until the
  inputs meet the hypotheses and an independent exact or rigorous check
  establishes the violation. Preserve the evidence for any
  `CONFIRMED_COUNTEREXAMPLE`.

## Orchestrate with Subagents

- Delegate bounded lemma drafts, verification scripts, and independent read-only
  adversarial audits to subagents. Assign subtle proofs and cross-lemma design
  to the strongest available model.
- Give each subagent the goal, permitted files, applicable instructions,
  relevant DAG entries, notation, algorithm specification, cited statements,
  required checks, and any documented interpreter or prover environment it
  needs. Keep the drafter's conversation and reasoning trace out of the audit.
- Review every diff and verification output before handing work back. Follow
  the guide's [Orchestrate with Subagents](../../docs/15_Agentic_Workflow.md#orchestrate-with-subagents)
  section. Do not commit unless requested.
