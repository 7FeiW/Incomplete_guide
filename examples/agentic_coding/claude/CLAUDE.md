# CLAUDE.md

For software or documentation work, read `docs/knowledge/development-cycle.md`
from the target project root. For experiments and scientific findings, read
`docs/knowledge/research-cycle.md`. Follow the relevant stage within the user's
authorized scope, including at resumption and handoff. In this example bundle,
the [development runbook](../docs/knowledge/development-cycle.md) and
[research runbook](../docs/knowledge/research-cycle.md) sit beside `claude/`.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```text
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

For work that spans sessions, keep one plan in `docs/plans/` relative to the
target project root. Read the relevant plan before resuming work and compare
its recorded evidence with the current code and Git diff.

- Keep the objective, steps, progress, blockers, validation evidence, and next
  action in that plan.
- Update its status and date at meaningful checkpoints. Use `PROPOSED`,
  `IN PROGRESS`, `BLOCKED`, `COMPLETED`, `ABANDONED`, or `SUPERSEDED`.
- Mark it `COMPLETED` only when acceptance criteria, required checks, and review
  are satisfied. Record why work was abandoned or link the superseding plan.
- Retain finished and stopped plans. A topic hub summarizes related plans and
  findings; each plan remains authoritative for its own task state.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
