# Research Project Guide Repository

*FW's Incomplete Guide to Python Research Codebase* is a work-in-progress
Markdown guide to practical Python computational-research workflows.

## Layout

- `README.md`: guide entry point and section list.
- `docs/`: numbered guide sections; filenames define reading order.
- `examples/`: supporting examples.
- `editorial/`: writing rules, style profile, source record, and review runbook.

## Working Rules

### Orchestrate with Subagents

- Delegate implementation work for code, configuration, and documentation to
  subagents. The main agent coordinates and does not implement delegated work;
  it reviews every returned diff, runs the relevant validation, and decides
  whether the result meets the task.
  Directly answer quick questions and perform a single lookup when delegation
  would add overhead without useful parallel work.
- Split larger tasks into bounded assignments with clear file or behavior
  scope. Run independent assignments in parallel; keep dependent changes
  ordered. Choose an inexpensive model for mechanical edits and searches, a
  mid-tier model for most implementation, and the strongest available model
  for subtle model or loss mathematics, difficult debugging, cross-module
  design, or work that a less capable agent could not complete.
- Give each subagent a self-contained brief with the goal, permitted files,
  applicable `AGENTS.md` files and the rules they link to, required environment
  and interpreter, expected report contents, and validation expectations. Name
  the project's actual interpreter or environment from its instructions. For
  example, a POSIX virtual environment may use `.venv/bin/python`, with the
  Windows equivalent `.venv\Scripts\python.exe`; do not assume an environment
  exists or replace a documented environment with an unverified one.
- Before accepting or handing back work, inspect every diff, check that changes
  stay within scope, and run the relevant validation end to end. Report actual
  failures and unrun checks clearly; do not claim success without observed
  evidence. Do not commit unless the user requests it.
- See [Orchestrate with Subagents](docs/15_Agentic_Workflow.md#orchestrate-with-subagents)
  for the human-facing workflow.

### Non-negotiable Writing Rules

1. Never fabricate citations. If a required citation is unknown, add a
   descriptive HTML TODO comment that identifies the claim requiring support.
   Do not insert an empty citation or invent authors, titles, venues, or
   publication years.
2. Ask when scientific content, the intended argument, or the correct technical
   phrasing cannot be established from the repository or supplied evidence.
3. Do not create thesis figures unless the user explicitly overrides this rule.
   During review-only tasks, report the missing figure without changing the
   file. When an edit requires a figure placeholder, preserve an existing
   placeholder or add a blank Markdown or HTML figure placeholder with a
   descriptive TODO comment, then ask what the figure should contain.

- Read the complete target section, nearby related sections, and existing
  duplicated guidance before editing. Prefer improving the canonical section.
- Preserve numbered section filenames. When adding, removing, or renaming a
  section, update `README.md` and every affected relative link.
- For documentation edits, read
  [`editorial/writing-rules.md`](editorial/writing-rules.md) and
  [`editorial/style.md`](editorial/style.md). For material external claims,
  commands, software behavior, or policy, also read
  [`editorial/sources.md`](editorial/sources.md). Use the
  [`documentation-review` runbook](editorial/workflows/documentation-review.md)
  for read-only reviews.
- Do not fabricate citations, URLs, behavior, command output, benchmarks, or
  policies. Use an authoritative source or a descriptive HTML TODO comment.
- Keep the guide focused on adaptable Python research practices. Clearly label
  project-specific or environment-specific examples.
- Treat shell commands as executable instructions: state prerequisites, shell,
  scope, and risks when relevant. Do not claim a command was tested unless it
  was executed in an appropriate environment.

## Markdown and Validation

- Use GitHub-Flavored Markdown, one level-1 title, nested headings without
  skips, fenced blocks with language tags, descriptive links, and blank lines
  around headings, lists, and code blocks.
- Keep examples small, copyable, and explicit about placeholders and platform
  assumptions. Do not expose credentials, private paths, or unpublished data.
- Review the diff for accidental changes, malformed fences, and heading errors;
  check changed relative links and image paths; run safe self-contained examples
  when practical.
- In the handoff, name the documents changed, substantive effect, checks run,
  and anything not verified.
