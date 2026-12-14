# Proof Cycle: Agent Runbook

Use this runbook for plan → draft → verify → freeze → summary on mathematical
proofs for algorithms, including correctness, loop invariants, termination,
convergence rates, iteration, time, space, or sample complexity, approximation
ratios, and algorithm equivalence.

This is an adaptable example. Before adoption, the project owner sets the
project paths, verification environment, optional formal prover setup, review
responsibilities, and permissions. Copy it to `docs/knowledge/proof-cycle.md`
in the target project and merge a pointer into its agent entry points. All
operational paths below are relative to that project's root; they describe
records to use or create as needed, not files supplied with this example.

For rationale and diagrams, see the
[human guide](../../../../docs/15_Agentic_Workflow.md#human-guide-and-agent-runbook).
After copying, update this explanatory link to the project's chosen guide.

## Inputs and Scope

- Read the user's requested outcome, permitted files and actions, and current
  project instructions. A review-only or audit-only request permits inspection
  and reporting; do not edit proof records or notation tables during that
  review.
- Identify the topic hub, notation and assumptions table, frozen algorithm
  specification, lemma dependency DAG, frozen lemma records, verification
  scripts, and prior review records. Use the project's existing locations; this
  example uses `docs/math/notation.md`, `docs/math/algorithm.md` (or a dedicated
  section in `notation.md`), `docs/plans/proof-dag.md`, `scripts/verify_lemmas/`,
  `docs/findings/proofs/`, `docs/hubs/`, and `docs/history/`.
- Obtain the documented Python environment, optional prover toolchain, and
  responsible human reviewers from project records. Do not invent them.
- Work within the authorized stage. Do not add, weaken, or silently modify
  assumptions, domains, definitions, or the frozen algorithm specification
  (pseudocode, update rules, stopping criteria, or step-size schedules)
  mid-proof without human approval. Ask the responsible person when a proof
  requires a new assumption or a change to the algorithm or theorem statement.

## Record Authority

| Record | Authoritative content |
| --- | --- |
| Notation & Assumptions Freeze Table (`docs/math/notation.md`) | Frozen symbols, spaces, norms, constants, domains, and standing assumptions |
| Algorithm Specification (`docs/math/algorithm.md` or section in `notation.md`) | Frozen pseudocode, update rules, inputs and outputs, stopping criterion, and step-size or schedule rules |
| Lemma Dependency DAG (`docs/plans/proof-dag.md`) | Theorem decomposition, per-lemma `Given` and `Target`, constant regime, dependencies, statuses, and next action |
| Verification Scripts (`scripts/verify_lemmas/`) | Executable symbolic checks, randomized numerical counterexample tests, and synthetic algorithm runs |
| Adversarial Review Record | Independent read-only line-by-line audit findings, defect list, and resolution status |
| Frozen Proofs (`docs/findings/proofs/`) | Human-reviewed lemma statements, proofs, verification evidence, scope, and correction history |
| Topic hub (`docs/hubs/`) | Current theorem status, open lemmas, owners, and links to the records above |
| History (`docs/history/`) | Dated prior context, including failed proof strategies, counterexamples, and withdrawn lemmas |

Resolve a summary discrepancy against its linked proof record, notation table,
algorithm specification, and verification evidence. Do not overwrite verification
results or frozen definitions to make a summary agree. If a frozen lemma
conflicts with a downstream proof or new counterexample, record the conflict and
trigger the invalidation flow in Section 5.

## 1. Resume from Evidence

1. Read the topic hub when one exists, then read `docs/math/notation.md`, the
   frozen algorithm specification (`docs/math/algorithm.md` when separate), and
   `docs/plans/proof-dag.md`.
2. Read the statements, conditions, and status of any frozen lemmas cited by
   the active work. Do not load internal proof derivations of already-frozen
   lemmas unless you are auditing or invalidating them.
3. Inspect the Git revision, working-tree status, relevant diff, and history.
   Preserve unrelated changes. Check that the active lemma's dependencies are
   frozen and that existing verification scripts match the current notation and
   algorithm specification.
4. Report mismatches, stale DAG statuses, or notation drift before drafting.
   During authorized work, reconcile stale task state before relying on it. Ask
   the responsible person about any mathematical ambiguity or assumption
   conflict affecting the next action.

## 2. Plan (Lemma DAG and Frozen Notation)

Do not attempt to prove a main theorem in one shot. Decompose the theorem into
a directed acyclic graph (DAG) of small, independent lemmas, each with an
explicit `Given` and `Target`, so that every step can be checked and reviewed
in isolation.

1. Freeze symbols, spaces, norms, constants, domains, and standing assumptions
   in `docs/math/notation.md`, and freeze the exact algorithm specification
   (pseudocode, update rules, inputs and outputs, stopping criterion, and
   step-size or schedule rules) in `docs/math/algorithm.md` or a dedicated
   section of `docs/math/notation.md` before drafting proofs. Agents must not
   introduce new standing assumptions, redefine frozen symbols, or alter the
   algorithm specification mid-proof to make a lemma easier without human
   approval.
2. Record the theorem decomposition in `docs/plans/proof-dag.md` (for example,
   loop invariants, termination, per-iteration descent or approximation steps,
   and final complexity or convergence bounds) and link it from the topic hub
   when present. Declare for each lemma whether constants are explicit or
   asymptotic ($O(\cdot)$ / $\tilde{O}(\cdot)$) and which parameters (such as
   dimension $d$, condition number $\kappa$, or log factors) they may depend on,
   so hidden dependencies do not drift when combining lemmas. Use explicit lemma
   statuses: `PLANNED`, `DRAFT`, `VERIFIED`, `FROZEN`, `UNDER REVIEW`,
   `BLOCKED`, `SUPERSEDED`, or `WITHDRAWN`.
3. Obtain human acceptance of the notation table, algorithm specification, and
   lemma DAG before drafting. An already accepted DAG need not be approved
   again unless a lemma statement, assumption, algorithm rule, constant regime,
   or dependency changes.

Use this minimum template for `docs/math/notation.md`:

```markdown
# Notation and Assumptions

- Status: <DRAFT or FROZEN>
- Owner: <responsible person>
- Reviewed: <YYYY-MM-DD and human reviewer, or pending>

## Symbols and Spaces

| Symbol | Type / Space | Definition | Constraints |
| --- | --- | --- | --- |
| `<x>` | `<R^d>` | `<input vector>` | `<\|x\|_2 \le R>` |

## Standing Assumptions

- **A1 (<short name>)**: <precise mathematical statement and domain>.
- **A2 (<short name>)**: <precise mathematical statement and domain>.
```

Use this minimum template for `docs/plans/proof-dag.md`:

```markdown
# Proof DAG: <main theorem or algorithm claim>

- Status: <PROPOSED, IN PROGRESS, BLOCKED, COMPLETED, ABANDONED, or SUPERSEDED>
- Owner: <responsible person>
- Notation: [notation.md](../math/notation.md)
- Algorithm spec: [algorithm.md](../math/algorithm.md) (or section in `notation.md`)

## Lemmas

| Lemma ID | Depends on | Given | Target | Constant regime | Status | Record |
| --- | --- | --- | --- | --- | --- | --- |
| `L1` | None | `<A1, algorithm spec, domain>` | `<loop invariant or one-step bound>` | `<explicit, or O(...) hiding ...>` | `PLANNED` | `docs/findings/proofs/L1.md` |
| `L2` | `L1` | `<A1, A2, L1>` | `<termination or potential decrease>` | `<explicit, or \tilde{O}(...) depending on d, \kappa>` | `PLANNED` | `docs/findings/proofs/L2.md` |
| `T1` | `L1, L2` | `<A1, A2, algorithm spec>` | `<convergence rate, complexity, or approximation bound>` | `<explicit, or O(...) with parameter list>` | `PLANNED` | `docs/findings/proofs/T1.md` |
```

## 3. Draft (One Leaf Lemma at a Time)

1. Select one leaf or ready lemma from `docs/plans/proof-dag.md` whose
   dependencies are already `FROZEN`. Do not draft dependent lemmas in parallel
   against unverified statements.
2. Write the draft in `docs/findings/proofs/<lemma-id>.md` with status `DRAFT`.
   Cite only the exact statements and conditions of frozen lemmas, not their
   internal derivations, to keep context small and prevent symbol drift.
3. Make every inequality, domain condition, loop-invariant preservation,
   stopping condition, measurability or regularity requirement, and algebraic
   justification explicit. State the exact rule or cited lemma used for each
   non-trivial transition.
4. Declare whether constants are explicit or asymptotic ($O(\cdot)$ /
   $\tilde{O}(\cdot)$) and list every parameter (such as dimension $d$, condition
   number $\kappa$, or log factors) they may depend on, matching
   `docs/plans/proof-dag.md`. When combining lemmas, propagate those parameter
   dependencies explicitly rather than absorbing them into an unqualified
   constant or $O(\cdot)$ term.
5. When citing an external theorem (such as Hoeffding's inequality, Bernstein's
   inequality, or standard convexity or concentration results), state its exact
   hypotheses and authoritative source, or mark a descriptive HTML `TODO`
   comment for human verification instead of relying on memory. Verify and
   show that every hypothesis holds under `docs/math/notation.md` and the
   lemma's `Given` conditions.
6. If the proof cannot go through under the frozen assumptions or frozen
   algorithm specification, stop drafting. Mark the lemma `BLOCKED` in the DAG,
   record the exact obstruction, and ask the responsible person whether to
   revise the lemma statement, add an assumption to `docs/math/notation.md`, or
   update the algorithm specification.

## 4. Verify (Three-Layer External Verification)

Do not rely on model self-checking ("check it again") to validate a proof.
Separate drafting from verification and apply external, deterministic, or
adversarial checks in layers.

### Layer 1: Symbolic and Numerical Counterexample Checks

1. Write a targeted verification script in `scripts/verify_lemmas/` for the
   active lemma and run it in the documented Python environment.
2. Use symbolic algebra (for example, SymPy) to check algebraic
   simplifications, derivatives, matrix identities, and closed-form bounds
   where applicable.
3. Use randomized numerical stress tests (for example, NumPy and SciPy) across
   valid parameter, vector, and matrix domains, including boundary cases and
   ill-conditioned inputs, to search for counterexamples. For algorithms, also
   run the actual algorithm or update step on synthetic and adversarial
   instances to test loop invariants, per-iteration descent or potential
   inequalities, stopping and termination behavior, approximation ratios, and
   empirical complexity or bound tightness.
4. Record the exact command, environment, exit code, seed, and observed result.
   If any test produces a counterexample, return the lemma to `DRAFT`
   immediately and preserve the counterexample in the record.

Numerical tests can falsify a claim, but passing them does not prove the lemma.

### Layer 2: Independent Read-Only Adversarial Audit

1. Delegate a line-by-line audit to an independent reviewer subagent with
   read-only access. Give the auditor only `docs/math/notation.md`, the frozen
   algorithm specification (`docs/math/algorithm.md` when separate), the exact
   statements of cited frozen lemmas, and the current lemma draft. Do not pass
   the drafter's reasoning trace or conversation history.
2. Instruct the auditor to check every step for logical validity, domain
   conditions, quantifier order, edge cases, adherence to the frozen algorithm
   specification, and symbol consistency against `docs/math/notation.md`. Check
   that any cited external theorem states its exact hypotheses and authoritative
   source (or an explicit `TODO` for human verification) with every hypothesis
   verified, and that explicit or asymptotic ($O(\cdot)$ / $\tilde{O}(\cdot)$)
   constant dependencies match `docs/plans/proof-dag.md` and propagate without
   hidden drift.
3. Require the auditor to flag any hand-waving phrase (such as "obviously" or
   "clearly"), skipped multi-step algebra, unstated assumption, silent change to
   the algorithm, unverified external theorem or missing hypothesis check, or
   undeclared constant dependency as a `Defect` with the exact line and reason.
   The auditor reports defects without rewriting the whole proof.
4. Record the audit outcome in the lemma's review record. Resolve every defect
   in `DRAFT`, then rerun the relevant Layer 1 checks and a fresh audit until
   no defects remain.

### Layer 3: Optional Formal Verification

For foundational lemmas or high-stakes theoretical results, formalize the lemma
in a proof assistant (such as Lean 4) so the type checker acts as a hard
deterministic check. This layer is optional and requires a configured prover
environment documented in the project. Record the exact prover version, file
path, and build command when used; do not claim formal verification unless the
prover checked the file without `sorry` or equivalent placeholders.

## 5. Freeze (Human Review Gate)

Agent verification prepares a lemma for review; it does not freeze it. A human
reviewer verifies the lemma statement, proof steps, Layer 1 to Layer 3
evidence, external-citation `TODO`s, constant-regime declarations, and
assumption scope before changing the status from `DRAFT` (or `VERIFIED`) to
`FROZEN` (or `REVIEWED`) in `docs/findings/proofs/<lemma-id>.md`.

Create or update `docs/findings/proofs/<lemma-id>.md` with this minimum record:

```markdown
# Lemma <lemma-id>: <short title>

- Status: <DRAFT, VERIFIED, FROZEN, UNDER REVIEW, SUPERSEDED, or WITHDRAWN>
- Owner: <responsible person>
- Reviewed: <YYYY-MM-DD and human reviewer, or pending>
- DAG: [proof-dag.md](../../plans/proof-dag.md)
- Notation: [notation.md](../../math/notation.md)
- Dependencies: <frozen lemma IDs, or none>
- Assumptions: <A1, A2, ... from notation.md>
- Statement: <exact mathematical statement>
- Constant regime: <explicit constants, or O(...) / \tilde{O}(...) with allowed parameter dependencies>
- Verification:
  - Layer 1: <script path, command, seed, exit code, and observed result, or n/a>
  - Layer 2: <adversarial audit date, reviewer record link, and defect status>
  - Layer 3: <formal proof path, prover version, and check result, or not run>
- Limitations: <edge cases, constant tightness, or scope bounds>
- Correction or successor: <dated reason and link, or none>

## Proof

<explicit step-by-step proof>
```

Record the actual human reviewer; do not claim a review that did not occur.

When a downstream proof, new counterexample, or approved assumption or algorithm
change questions a frozen lemma:

1. Mark the affected lemma `UNDER REVIEW` in its record and in
   `docs/plans/proof-dag.md`, flag any dependent lemmas in the DAG, and note
   the issue in the topic hub.
2. After human review and any required re-verification, restore `FROZEN` with a
   dated explanation, mark `SUPERSEDED` with a link to the replacement lemma,
   or mark `WITHDRAWN` when the claim should no longer be used.
3. Preserve the original statement, counterexample or defect evidence, and
   correction history. Do not silently rewrite a frozen lemma.

## 6. Summarize and Hand Off

1. Update `docs/plans/proof-dag.md` with the current status of the active lemma
   and its dependents. Mark the DAG `COMPLETED` only when the main theorem and
   every dependency are `FROZEN` and required checks are satisfied.
2. Update `docs/math/notation.md` (and `docs/math/algorithm.md` when used) only
   with human-approved changes, and refresh the topic hub with the current
   theorem status, open lemmas, blockers, and next action.
3. Review the diff, changed relative links, and heading anchors.
4. Report changed paths, exact verification commands and observed results,
   Layer 2 audit status, Layer 3 status (if applicable), pending human review,
   unverified items, uncommitted work, and the next action with its owner.

## Stopping Conditions

- Stop at the requested stage or accepted lemma scope. Hand off a reviewable
  result; do not start drafting the next lemma or modify frozen assumptions or
  the algorithm specification without authorization.
- If a proof is blocked by a missing assumption, counterexample, or
  unconfigured verification environment, mark the authorized DAG update
  `BLOCKED` with evidence, the decision or prerequisite needed, and a next
  action. During review-only work, report the proposed status change without
  writing it.
- Never invent citations, algebraic justifications, passing scripts, formal
  proof checks, or human approval. Distinguish verified steps, counterexample
  checks, and unreviewed drafts.
