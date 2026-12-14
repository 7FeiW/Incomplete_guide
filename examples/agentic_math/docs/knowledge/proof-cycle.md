# Proof Cycle: Agent Runbook

Explore an open question, then plan, draft, verify, and freeze each proof
before summarizing the result. Use this workflow for algorithm correctness,
termination, convergence, complexity, approximation, and equivalence claims.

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

For a new question without proof records or an active lemma, start with
[Explore an Open Question](#explore-an-open-question). Otherwise, resume
from the existing records.

1. For an existing proof, read the topic hub when available, then read
   `docs/math/notation.md`, the frozen algorithm specification
   (`docs/math/algorithm.md` when separate), and `docs/plans/proof-dag.md`.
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

### Explore an Open Question

If the claim or proof strategy is unsettled, start from the research question
and any existing constraints. Keep conjectures, alternative assumptions,
candidate potential functions, and weaker conclusions in exploratory notes.
Try small or extreme inputs, search for counterexamples, and record where
each strategy fails. Use the numerical checks in Section 4 for suspect cases.

Propose a precise target, the assumptions it needs, and a candidate proof
strategy. Explain any gap between that target and the original question.
Only an accepted plan can promote a proposal to a proof obligation. Skip
exploration when resuming an accepted plan.

## 2. Plan (Lemma DAG and Frozen Notation)

Do not attempt to prove a main theorem in one shot. Decompose the theorem into
a directed acyclic graph (DAG) of small lemmas, each with an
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

Choose the checks that apply to each target. A total correctness claim needs
both the correctness and termination checks.

| Claim | What to establish |
| --- | --- |
| Correctness | State preconditions, initialize and preserve each invariant, and derive the postcondition at exit. |
| Termination | Give a well-founded measure that strictly decreases on each continuing step, or another argument that rules out infinite runs. |
| Convergence | Identify the quantity that converges, justify the recurrence or other controlling bound, and prove the limiting argument. |
| Convergence rate | Solve the bound from its initial value and track constants, parameter ranges, and iteration indices. |
| Complexity | Define the cost model and input size. Account for preprocessing, work per step, iteration count, and any space or sample bounds claimed. |
| Randomized guarantees | Specify the probability space, conditioning, independence used, and how failure probabilities combine. |
| Approximation | Establish feasibility, define the optimum and comparison direction, and handle a zero denominator for ratio bounds. |
| Algorithm equivalence | Match initial states, updates, stopping conditions, and outputs under the stated correspondence. |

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

- Research question: <original request>
- Theorem: <exact accepted target, including quantifiers>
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
   against unverified statements. Record the exact revisions of the notation,
   algorithm, and each cited lemma using immutable project revision IDs or
   content hashes. Check them before reuse. A mismatch requires review under
   Section 5. Treat the main theorem as the final node in this same process.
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
   active lemma and run it in the documented Python environment. If no
   meaningful executable check applies, record `N/A` with the mathematical
   reason and proceed to Layer 2. Missing tools for a required check are a
   blocker.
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
4. Record the command, environment, exit code, seed, cases, tolerances, and
   observed results. Distinguish skipped checks and execution errors from
   completed tests.

For numerical searches, scale the screening tolerance to the calculation.
Add an absolute floor only when the error analysis justifies it. Preserve the
inputs and classify the result.

- `PASS` means no violation was detected in the tested cases. The proof still
  needs an independent audit.
- `SUSPECTED_COUNTEREXAMPLE` means a test flagged a possible violation.
  Pause verification. For a frozen claim, trigger Section 5 immediately.
  Check the implementation and input assumptions, then
  repeat with higher precision or exact arithmetic. Document any rounding or
  implementation error and rerun corrected checks.
- `CONFIRMED_COUNTEREXAMPLE` requires a valid input and a violation established
  exactly or with a justified error bound. Block the claim and seek a decision
  on its scope.

### Layer 2: Independent Read-Only Adversarial Audit

1. Delegate a line-by-line audit to an independent reviewer subagent with
   read-only access. Supply the frozen notation and algorithm, relevant DAG
   entries (including constants and dependencies), exact statements and
   conditions of cited frozen lemmas at the recorded revisions, the current
   draft, and sources for external results. Do not pass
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

### Audit the Complete Theorem

Before marking the main theorem `VERIFIED`, have an independent read-only
reviewer trace the entire argument. Supply the original question, accepted
target, full DAG, frozen notation and algorithm, cited proof records, and
the theorem draft. Record the revisions reviewed and findings.

1. Check each application against the cited lemma's hypotheses. Match domains,
   quantifiers, parameter choices, and probability guarantees. For example, a
   claim that an error is at most 1 in expectation allows an error of 2
   half the time and 0 otherwise. It cannot justify a step requiring an
   error of at most 1 almost surely.
2. Recompute accumulated errors, failure probabilities, and constant
   dependencies across the chain. Check any limits and stopping rules.
3. Compare the conclusion with the exact algorithm and original question.
   State any approved narrowing of scope explicitly.

Resolve defects at their source and repeat affected checks and audits,
including this audit. Use Section 5 if a frozen dependency is in doubt.

## 5. Freeze (Human Review Gate)

Move a draft to `VERIFIED` only after all required checks and audits are
complete and all defects and citation questions are resolved. This status
means ready for human review. Only the human reviewer can mark it `FROZEN`
after checking the statement, assumptions, proof, constants, dependency
revisions, and verification evidence. Keep the proof record and DAG in sync.

Create or update `docs/findings/proofs/<lemma-id>.md` with this minimum record:

```markdown
# Lemma <lemma-id>: <short title>

- Status: <DRAFT, BLOCKED, VERIFIED, FROZEN, UNDER REVIEW, SUPERSEDED, or WITHDRAWN>
- Owner: <responsible person>
- Reviewed: <YYYY-MM-DD and human reviewer, or pending>
- DAG: [proof-dag.md](../../plans/proof-dag.md)
- Notation: [notation.md](../../math/notation.md)
- Input revisions: <notation and algorithm IDs or hashes>
- Dependencies: <frozen lemma IDs with revisions, or none>
- Assumptions: <A1, A2, ... from notation.md>
- Statement: <exact mathematical statement>
- Constant regime: <explicit constants, or O(...) / \tilde{O}(...) with allowed parameter dependencies>
- Verification:
  - Layer 1: <script, environment, command, seed, exit code, result, or N/A with reason>
  - Layer 2: <adversarial audit date, reviewer record link, and defect status>
  - Theorem audit: <review record and revisions for the main theorem>
  - Layer 3: <formal proof path, prover version, and check result, or not run>
- Limitations: <edge cases, constant tightness, or scope bounds>
- Correction or successor: <dated reason and link, or none>

## Proof

<explicit step-by-step proof>
```

Record the actual human reviewer; do not claim a review that did not occur.

Follow these steps when a proof is in doubt or a recorded input revision
changes, including a change to a cited lemma, assumption, or algorithm.

1. Suspend use of the affected lemma and all direct and indirect dependents,
   including the main theorem. Mark affected frozen nodes `UNDER REVIEW` and
   unfinished nodes `BLOCKED` in the DAG and any existing proof records.
   Reopen a completed DAG as `BLOCKED` and update the topic hub. Leave
   unrelated branches available.
2. Recheck affected nodes in dependency order. Resume a blocked draft only
   once its dependencies are frozen and the blocker is resolved. For each
   suspended result, repeat affected checks and audits against the recorded
   or newly approved revisions. Obtain human review before restoring `FROZEN`
   with a dated explanation. Mark replaced results `SUPERSEDED` with a link
   to the replacement, or `WITHDRAWN` if no longer usable.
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
