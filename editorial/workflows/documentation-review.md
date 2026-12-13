# Documentation Review

A read-only review of one or more guide sections. Run all passes for a full
review, or only the passes the task names. Each pass is independent.

## Inputs

- The target numbered section or sections.
- The task's requested review scope, passes, and intended audience.
- Relevant entries in [`../sources.md`](../sources.md) when the text contains
  material external claims.

## Procedure

Start with these steps for every review:

1. Read `AGENTS.md`, [`../writing-rules.md`](../writing-rules.md),
   [`../style.md`](../style.md), the complete target section, and nearby
   sections on the same topic.
2. Inspect the existing terminology, cross-references, commands, examples, and
   source links relevant to the requested scope.

Then run the requested passes:

1. **Structure and reading order.** Read the headings alone as an outline. Check
   the `README.md` section list against the numbered filenames, and decide
   where each topic's canonical home is. Flag duplicated or misplaced guidance.
2. **Section by section.** Review one section at a time against the style
   profile and writing rules. Keep findings tied to that section.
3. **Unclear or unsupported claims.** Flag ambiguous recommendations, missing
   prerequisites, missing platform or version conditions, an unstated
   comparison basis, and "always" or "never" without scope. For each, report
   the location, the quote, the issue, and either an evidence-grounded fix or a
   question for the author.
4. **Terminology.** Check for current, accepted Python and tooling terms, one
   term per concept, correctly capitalized product and tool names, and jargon
   defined for the stated audience. Report the original term, location,
   suggested replacement, and reason. Do not change meaning.
5. **Pruning.** Identify sections or examples that could move or go, and state
   what would be lost. Flag repeated guidance across sections and
   throat-clearing.
6. **Whole-guide consistency.** Check cross-links and anchors, command style,
   placeholder conventions, version numbers repeated across sections, and
   terminology across sections. Check links manually unless the repository
   provides a tool for it.
7. **Voice and readability.** Check for uniform cadence, repeated templates,
   noun chains, meta-signposting, and the patterns the style profile lists to
   avoid. Read passages aloud and flag any that need two readings.

For each finding, report the guide section, the issue, its consequence,
evidence inspected or unavailable, and a suggested next action. Distinguish
demonstrated errors from questions and optional style preferences.

Do not edit files. Report the review scope, passes run, files read, checks
performed, and anything that could not be verified.

## Outputs and Stopping Conditions

Return a read-only, location-specific report. Stop after reporting findings; an
editor applies any selected changes in a separate task and checks the resulting
diff, links, fenced blocks, and safe examples as required by `AGENTS.md`.
