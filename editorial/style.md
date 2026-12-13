# Guide Style Profile

This profile defines the guide's voice for new and revised text. It is a
profile, not a rigid template. Follow [`writing-rules.md`](writing-rules.md)
for evidence, scope, and review rules. Technical accuracy takes priority over
stylistic consistency.

## Voice and Structure

The guide is a practical how-to for research programmers with varied
software-engineering experience. It is direct, methodical, and problem-driven.

### Arc

- Lead with the practical problem, then the options, the recommendation, how
  to apply it, and its tradeoffs or limits. Not every section needs every
  step.
- Use concise headings that name a task or outcome, such as "Pin Dependencies
  for Reproducible Runs". Put qualifications in the body, not the heading.
  Read the headings alone as an outline; they should show the section's order.

### Explaining Tools and Commands

- Say what goes in, what happens, what comes out, and why each step is needed.
  Use purpose clauses ("to keep results reproducible", "so that the job can
  resume").
- Keep the same subject across a sequence of actions. Repeat a precise noun
  instead of an ambiguous "it" or "this".
- Define a term in words before using a flag, config key, or notation. After a
  formula or config example, say what it means for the reader.
- Do not explain terms the audience already knows or restate what a definition
  already implies.

### Paragraphs and Flow

- Start with the broad point, then give detail. Give each paragraph one
  purpose, and let the reasoning, not a fixed template, set the structure.
- Vary sentence length. Avoid runs of very short paragraphs, and break up a
  paragraph that carries several tasks.
- Connect paragraphs by their logic: extend, contrast, next stage, or answer.
  Remove transitions that only announce the next topic.

### Person and Tense

- Use second person ("you") and imperatives for procedures. Use "we" sparingly,
  for example when walking through an example together.
- Use the present tense for behavior and definitions. Use the future or
  conditional for optional or proposed steps.
- Contractions are acceptable occasionally. Use US spelling, straight ASCII
  quotes and apostrophes, and no em dashes in new or revised text.

### Recommendation Strength

- Make the status of each statement clear: a requirement, a recommendation, an
  option, or a project-specific example. Prefer "use X when ..." to a bare
  "always use X".
- Do not write "always" or "never" without a stated scope.
- Distinguish tested behavior from expected behavior. State a caveat once, where
  it applies, without defensive hedging.
- Put the recommendation first, then the qualification. Prefer a specific
  observation over "this greatly improves workflows".

### Characteristic Patterns

- Problem and fix: "[Common approach] is quick to set up, but [problem]. To
  [goal], use [tool] to [mechanism]."
- Comparison on one explicit axis: "[A] is [advantage] but [cost]; [B] is
  [advantage] but [cost]. For most research projects, use [X] because [reason]."
- Limit, consequence, remedy: "[Limitation] means [consequence]. To avoid it,
  [remedy]."

## Content Types

### Section Openings

- State what the section helps the reader do and when it applies. Name a
  prerequisite only if the reader must already have it.
- Skip throat-clearing and background the reader does not need to act.

### Conceptual Explanations

- Define the concept first, then show a small concrete case. Say what the case
  illustrates, and do not present it as typical unless that is true.
- Explain a diagram or screenshot in the text and say what the reader should
  take from it. Follow the figure rule in `AGENTS.md`.

### Step-by-Step Procedures

- Use a numbered list for ordered steps. Start each step with a verb, and give
  one action per step. State the expected result of a step when the next step
  depends on it.
- State what the reader needs before step 1, and what is finished at the end.

### Commands and Code Blocks

- Tag fences with a language, and name the shell or platform when it matters.
- State prerequisites, working directory, scope, and risks before a command that
  changes state, deletes data, or uses the network.
- Mark placeholders consistently, such as `<project-name>`, and say what to
  substitute.
- Show output only if you observed it, and say where it came from. Otherwise
  describe the expected result in words.

### Tool and Option Comparisons

- Choose one axis, such as reproducibility, portability, install speed, or
  maintenance cost, and compare every option on it before recommending one.
- Do not dismiss an alternative without a stated reason. Say when the
  alternative is the better choice.

### Pitfalls, Limitations, and Troubleshooting

- Name the symptom or limit, its consequence, and a remedy or workaround. If no
  remedy is known, say so instead of implying one.
- Keep limits specific to the topic. Skip generic disclaimers.

## Terminology and Formatting

- Use accepted current Python and tooling terms, and one term per concept.
  Define jargon at first use for the stated audience.
- Capitalize product and tool names as their projects do, and keep paired terms
  consistent, such as "source distribution" and "wheel".
- Use full names for cross-references, with descriptive link text.
- Cite exact counts, versions, and dates only with a source that names them.
- Use plain words: "use" not "utilize", "improve" not "enhance", "works
  better" not "exhibits superior performance". Keep a technical term when it
  adds precision.

## Patterns to Avoid

- Hype words such as "powerful", "seamless", "revolutionary", "game-changing",
  and "transformative".
- Filler openings and closings, such as "In today's fast-moving landscape",
  "plays a crucial role", "It is important to note that", and a closing
  "In summary" that repeats the section.
- Emphatic certainty markers such as "obviously", "clearly", "simply",
  "definitely", and "of course", which also hide steps a beginner may miss.
- Jokes, exclamation marks, and casual asides that add nothing.
- Ornate transitions (furthermore, nevertheless) where a plain one works.
- Unneeded synonyms for an established term, single-use abbreviations, and
  long noun chains.
- Mechanical repetition of openings or templates, restating a point without new
  information, and presenting an assumption as a fact or an untested step as
  verified.

## Illustrative Passages

These hypothetical passages show the voice. They are style illustrations, not
verified claims about any tool.

Definition, mechanism, and purpose:

```markdown
A lock file records the exact version of every dependency that an environment
resolved. Installing from it recreates the same set of packages, so a
collaborator can rerun your analysis without resolving versions again.
```

Workflow with output:

```markdown
First, create the environment from the project root. Then install the project
in editable mode, so that changes under `src/` take effect without
reinstalling. The result is an environment you can delete and rebuild from
the repository alone.
```

Comparison with a bounded recommendation:

```markdown
Option A is quick to set up, but its results depend on what is already
installed on the machine. Option B takes longer to configure and gives the same
result on other machines that follow the same setup. For a project that others
will rerun, use Option B.
```

Limitation, consequence, and remedy:

```markdown
This check covers only the functions that have tests. An untested function can
change behavior without any failure, so add a test before you refactor it.
```

## Meaning-Sensitive Edits

- Preserve commands, code, paths, versions, numbers, units, links, headings,
  and stated uncertainty unless the task explicitly changes them.
- Do not strengthen a recommendation or conclusion while editing for style.
- Flag a sentence that needs a technical or editorial decision instead of
  silently resolving it.
