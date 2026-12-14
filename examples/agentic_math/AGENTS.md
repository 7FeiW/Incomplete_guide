# Project context

This is an adaptable example entry point for an agent-assisted
mathematical-proof project focused on algorithms (such as correctness, loop
invariants, termination, convergence rates, iteration, time, space, or sample
complexity, approximation ratios, and algorithm equivalence). Before adoption,
set the project paths, documented Python verification environment, optional
formal prover, and human reviewers; operational paths below other than the proof
runbook describe records to create or link in the target project.

## Canonical knowledge

- Proof runbook: [docs/knowledge/proof-cycle.md](docs/knowledge/proof-cycle.md)
- Frozen notation and standing assumptions: `docs/math/notation.md`
- Frozen algorithm specification (pseudocode, update rules, stopping criteria,
  and schedules): `docs/math/algorithm.md` (or a dedicated section in
  `docs/math/notation.md`)
- Lemma dependency DAG and statuses: `docs/plans/proof-dag.md`
- Lemma records and frozen proofs: `docs/findings/proofs/`

## Environment and validation

- Document the project's Python verification environment (for example, `uv` or
  `.venv/bin/python`) and any optional prover toolchain before running checks;
  do not assume or invent an unverified environment.
- Verification scripts in `scripts/verify_lemmas/` run symbolic identities,
  numerical counterexample searches, and synthetic or adversarial algorithm runs
  (testing loop invariants, per-iteration descent, termination, and empirical
  complexity).
- Record the exact command, environment, seed, and exit code in the lemma's
  verification section.

## Proof rules

- Read `docs/math/notation.md`, the frozen algorithm specification,
  `docs/plans/proof-dag.md`, and the
  [proof runbook](docs/knowledge/proof-cycle.md) before drafting or reviewing.
- Do not silently add, weaken, or modify assumptions, domains, definitions, or
  the frozen algorithm specification or pseudocode mid-proof without human
  approval. If a proof requires changing an assumption, update rule, step size,
  or stopping criterion, mark the lemma `BLOCKED` and ask the responsible
  reviewer.
- Draft one leaf or ready lemma at a time from `docs/plans/proof-dag.md` whose
  dependencies are already `FROZEN`, declaring explicit constants or asymptotic
  ($O(\cdot)$ / $\tilde{O}(\cdot)$) parameter dependencies.
- Cite only `FROZEN` lemma statements and conditions, not their internal
  derivations, unless you are auditing or invalidating a frozen lemma.
- Separate drafting from verification: run Layer 1 symbolic, numerical, and
  synthetic algorithm checks where applicable, and delegate Layer 2
  line-by-line adversarial auditing to an independent read-only reviewer
  without passing the drafter's reasoning trace.
- Require human review before changing a lemma's status to `FROZEN` in
  `docs/findings/proofs/` or `docs/plans/proof-dag.md`.
- Do not invent citations, external theorem hypotheses, algebraic steps, check
  results, or human approval; mark unverified external claims with a descriptive
  HTML `TODO` comment.

### Orchestrate with Subagents

- Delegate bounded lemma drafts, verification scripts, and independent read-only
  adversarial audits to subagents, keeping the drafter and auditor isolated.
  Assign subtle proofs and cross-lemma design to the strongest available model.
- Give each subagent a self-contained brief with the goal, permitted files,
  applicable `AGENTS.md` and runbook rules, frozen notation, algorithm
  specification, cited lemma statements, documented interpreter or prover
  environment, and required checks.
- Review every diff and verification output before handing work back. Follow the
  [proof runbook](docs/knowledge/proof-cycle.md) and the guide's
  [Orchestrate with Subagents](../../docs/15_Agentic_Workflow.md#orchestrate-with-subagents)
  section. Do not commit unless requested.
