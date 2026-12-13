# Version Control and Git

> "I'm not a great programmer; I'm just a good programmer with great tools." - Linus Torvalds

<!-- TODO: Verify the wording and attribution of the Linus Torvalds quotation against an authoritative source. -->

Use Git to track code changes, review contributions, and identify the code used
at research milestones. Choose the workflow below that fits a solo project or
a team.

## Table of Contents

- [Git Clients and Extensions](#git-clients-and-extensions)
- [Essential Git Commands](#essential-git-commands)
- [Git Workflows for Research Projects](#git-workflows-for-research-projects)
    - [What is a Git Branch?](#what-is-a-git-branch)
    - [Aligning Branches with Research Ideas](#aligning-branches-with-research-ideas)
    - [Choosing Your Next Step](#choosing-your-next-step)
    - [Workflow for One Researcher](#workflow-for-one-researcher)
        - [Commit Small, Meaningful Changes](#commit-small-meaningful-changes)
        - [Use Tags for "Published" States](#use-tags-for-published-states)
    - [Workflow for a Team](#workflow-for-a-team)
        - [Branching Model](#branching-model)
        - [Pull Request](#pull-request)
        - [Collaboration Guidelines](#collaboration-guidelines)
- [Why Not Use a Feature-Based Workflow?](#why-not-use-a-feature-based-workflow)
- [Why Not Use GitHub Flow?](#why-not-use-github-flow)
- [Further Reading and Tools](#further-reading-and-tools)
- [What to Ask an LLM Agent](#what-to-ask-an-llm-agent)

## Git Clients and Extensions

- **Git (CLI)**: The canonical tool; learn the core commands below.
- **[Fork](https://git-fork.com/)**: Graphical Git client.
- **[GitLens](https://marketplace.visualstudio.com/items?itemName=eamodio.gitlens)**: Git extension for Visual Studio Code.

## Essential Git Commands

Use these commands as a reference when working with Git:

- **`git init`**: Initialize a new Git repository.
- **`git clone <url>`**: Clone a repository into a new directory.
- **`git status`**: Show the working tree status.
- **`git add <file>`**: Add file contents to the index (staging area).
- **`git commit -m "message"`**: Record changes to the repository.
- **`git push`**: Update remote refs along with associated objects.
- **`git pull`**: Fetch from and integrate with another repository or a local branch.
- **`git log`**: Show commit logs.
- **`git branch`**: List, create, or delete branches.
- **`git checkout <branch>`** / **`git switch <branch>`**: Switch to an existing branch.
- **`git merge <branch>`**: Join two or more development histories together.

## Git Workflows for Research Projects

Research milestones may be figures, models, datasets, or papers rather than
production deployments. Choose a workflow that supports:

- Repeated experiment and revision cycles.
- Frequent integration of useful code changes.
- Temporary isolation for changes that could break the shared baseline.
- Tags for the code states used at scientific milestones.

### What Is a Git Branch?

A **branch** in Git is a lightweight movable pointer to a commit. As you make commits on a branch, its pointer moves forward automatically. This guide calls the main development branch `main`; the initial name depends on Git's version and configuration. When creating a new repository, `git init -b main` explicitly selects that name. See the [Git initialization documentation](https://git-scm.com/docs/git-init).

Think of a branch as a separate line of development. You can create a branch to
work on a feature or fix a bug without affecting the main codebase. Once the
work is done, you can merge that branch back into the main branch.

### Aligning Branches with Research Ideas

In research, a branch can isolate code changes needed to test a hypothesis or experiment. Runs that only change configuration values do not necessarily need separate branches.

- **`main` branch**: Your stable, runnable baseline code.
- **Feature branch**: A specific experiment (e.g., `experiment/new-loss-function`, `idea/transformer-backbone`).

This isolation lets you develop an idea without changing the shared baseline. Merge useful code after checking it. If an idea fails, retain any code and run records needed to explain the result before discarding the branch. A practical default is to use a branch when a change could break the existing codebase or when multiple people work on the project.

### Choosing Your Next Step

Use this decision flow for the solo and team workflows described below. A pull request (PR) proposes changes for review and merging. Tagging is a later milestone decision: both development paths record changes in commits.

```mermaid
flowchart TD
    A{"Working with a team?"} -->|Yes| B["Create a short-lived change branch"]
    A -->|No| C{"Is the change small and low risk?"}
    C -->|Yes| D["Check the change and commit to main"]
    C -->|No| E["Create a temporary change branch"]
    B --> F["Commit focused changes and open a PR"]
    F --> G["Review, pass checks, and merge to main"]
    E --> H["Commit and check working increments; optionally use a PR"]
    H --> I["Merge checked increments to main"]
    D --> J{"Scientific milestone to preserve?"}
    G --> J
    I --> J
    J -->|Yes| K["Verify the intended commit and preserve run records"]
    K --> L["Create and publish an annotated milestone tag"]
    J -->|No| M["Continue development"]
    L --> M
```

For runs that only vary configuration values, a separate branch may be unnecessary. Keep the configuration and code revision with each run's records. See [Use Tags for "Published" States](#use-tags-for-published-states) for what to preserve alongside a milestone tag.

### Workflow for One Researcher

Use a simple workflow centered on `main`. For small, checked changes, committing directly to `main` can be practical when you are the only developer. For larger or disruptive changes, use a temporary branch and integrate small, working increments frequently. A PR is optional for solo work but can provide a useful review record.

#### Commit Small, Meaningful Changes

Keep source material needed to understand and reproduce the work in Git. Typical tracked files include:

- Python modules and scripts.
- Tests and small test fixtures.
- Configurations and environment specifications or lock files.
- Documentation, manuscript source, and maintained notebooks.
- Small provenance records and data retrieval instructions.

Store large datasets, model files, and generated outputs in a documented, durable location, such as institutional data storage. See [Research Data and Run Outputs](02_Project_Structure.md#research-data-and-run-outputs) for storage and provenance guidance, and [Git Hygiene](02_Project_Structure.md#git-hygiene) for exclusions.

Commit small, meaningful changes often and use concise, descriptive messages. Examples:

- `Add dropout hyperparameter to model config`
- `Fix off-by-one error in data indexing`
- `Implement LR sweep experiment`
- `Update methods text in manuscript`

Avoid vague messages like "fix stuff" or "update file".

#### Use Tags for "Published" States

A **tag** is a named reference to a particular point in Git history, usually a commit. Think of it as a bookmark for a version you want to find again: `v0.1-preprint` can identify the code used for a preprint submission. Creating a tag names an existing commit; it does not create a new code snapshot or capture uncommitted edits or external datasets.

A branch moves forward as you commit new work on it, while a tag stays at the commit it names unless explicitly changed. For example, `main` can advance through several revisions while `v0.1-preprint` still identifies the submitted version. Treat published milestone tags as stable references: give a later milestone a new tag name instead of moving the old one.

The figure shows an example history from left to right. Each circle represents a commit; the letters are illustrative labels, not actual Git commit hashes.

```mermaid
gitGraph LR:
    commit id: "A"
    commit id: "B" tag: "v0.1-preprint"
    branch experiment
    commit id: "C"
    commit id: "D"
    checkout main
    commit id: "E"
    merge experiment id: "F" tag: "v1.0-paper"
    commit id: "G"
```

The `experiment` branch starts at B and adds C and D while `main` adds E. Merge commit F joins both histories and is tagged `v1.0-paper`. After the next commit, `main` points to G, while the preprint tag still identifies B and the paper tag still identifies F. The experiment branch, if retained after merging, still points to D. The branch labels identify development lanes in this figure; tags label specific commits.

Git supports **lightweight tags**, which are plain named references, and **annotated tags**, which also record the tagger's identity, date, and a message. Use annotated tags for scientific milestones when that context is useful; the examples below create them with `-a` and supply their messages with `-m`. See [Tagging in Pro Git](https://git-scm.com/book/en/v2/Git-Basics-Tagging).

When creating a named tag without an explicit commit argument, Git targets `HEAD`, the currently checked-out commit. See the [Git tag documentation](https://git-scm.com/docs/git-tag).

These examples work in Bash or PowerShell from an existing repository. They assume a configured Git identity, a writable remote named `origin`, and unused example tag names. First commit and verify the intended milestone state, then create and publish its tag. At preprint submission:

```bash
git tag -a v0.1-preprint -m "Version for preprint submission"
git push origin tag v0.1-preprint
```

Later, after committing and verifying the changes for the accepted manuscript, tag that state:

```bash
git tag -a v1.0-paper -m "Final version matching accepted manuscript"
git push origin tag v1.0-paper
```

Each push publishes only the named tag and the objects it needs. Avoid `git push origin --tags` when you only intend to publish one milestone, because it pushes all local tags. See the [Git push documentation](https://git-scm.com/docs/git-push). Preserve the environment, configuration, seeds where applicable, input provenance, and output location with the run records; a code tag alone is insufficient to reproduce a result.

### Workflow for a Team

A **trunk-based development workflow** can suit research teams that want to integrate changes frequently into one shared branch, the trunk (`main`). Keep change branches short-lived: aim for a couple of days and split larger tasks into working increments. The [trunk-based development guide](https://trunkbaseddevelopment.com/short-lived-feature-branches/) describes this integration model. An experiment may run for weeks without requiring its code changes to remain unmerged for that duration.

Frequent integration may reduce the size of merge conflicts and make review easier. It does not guarantee reproducibility: retain run metadata and check the integrated code. The commit and tagging guidance for one researcher also applies here.

#### Branching Model

- **`main`**: The shared integration branch. Keep it runnable and stable through appropriate checks and reviewed pull requests.
- **Temporary change branches**: Keep each branch focused on one change, including features, fixes, and refactoring. Merge checked increments frequently and delete branches after merging.
- **Exceptions**: A disruptive investigation may need longer isolation. Document why, keep it synchronized with `main`, and plan how useful changes will be integrated. Treat this as an exception, not the default refactoring workflow.

This default uses no separate `develop` branch. A deployment requirement alone does not require one. Add a separate integration or maintenance branch only when the project has a specific need, and document its purpose and merge direction as an alternative workflow.

The diagram shows how two researchers contribute changes through separate
branches and PRs, then tag the integrated code at a milestone:

```mermaid
flowchart TB
    subgraph "Researcher A"
        A1[Create branch A] --> A2[Work on experiment]
        A2 --> A3[Commit & push]
        A3 --> A4[Create PR]
    end
    
    subgraph "Researcher B"
        B1[Create branch B] --> B2[Work on analysis]
        B2 --> B3[Commit & push]
        B3 --> B4[Create PR]
    end
    
    A4 --> C[Review each other's PRs]
    B4 --> C
    
    C --> D{Merge approved?}
    D -->|Yes| E[Merge to main]
    D -->|No| F[Request changes]
    F --> A2
    F --> B2
    
    E --> G[main: Integrated work]
    G --> H[Tag: v1.0-experiment]
    
    style G fill:#e1f5fe
    style H fill:#fff3e0
```

#### Pull Request

For this team workflow, agree on PR requirements such as:

- Relevant checks pass and existing functionality still works.
- The description explains the change and how it was validated.
- Commit messages are clear.
- Another team member reviews and approves the change.

#### Collaboration Guidelines

For teams adopting this workflow:

- Use a branch and reviewed PR for contributions to `main`.
- Keep PRs small and focused.
- Document experimental branches and any need for longer isolation.
- Tag important analysis states.
- Use issues to track tasks and bugs.

## Why Not Use a Feature-Based Workflow?

Feature branches are compatible with the workflow above. The useful comparison is how long changes remain isolated and how much work accumulates before review. Short, focused branches support frequent integration; branches that diverge for weeks may require more reconciliation and larger reviews.

Git Flow is a distinct model with separate development and release-related branches, not a synonym for feature branches. Its additional structure may help projects maintaining versioned releases, but also adds branches and merge paths to manage. Use it when those release needs justify the maintenance burden. See the [original Git Flow description and its author's subsequent guidance](https://nvie.com/posts/a-successful-git-branching-model/).

## Why Not Use GitHub Flow?

GitHub Flow is a reasonable choice for research projects. Its branch, review, and merge process closely matches the team workflow above, and it does not require immediate deployment after merging. See [GitHub's workflow documentation](https://docs.github.com/en/get-started/using-github/github-flow).

Use it when pull requests help the team discuss and check changes. Keep branches short-lived if frequent integration is the goal, and use tags and archived run records for scientific milestones. A solo researcher can choose the simpler direct-to-`main` option described earlier.

## Further Reading and Tools

- [Git command reference](https://git-scm.com/docs).
- [Pro Git book](https://git-scm.com/book/en/v2).
- [pre-commit](https://pre-commit.com/).

## What to Ask an LLM Agent

Avoid: "Fix my Git repository."

Ask instead:

```text
Inspect the repository's Git status, recent history, branches, ignore rules,
and any documented release or collaboration workflow. Explain the current state
and identify risks such as generated files, missing run records, or uncommitted
changes. Propose the smallest safe next steps, including exact commands and
their effects. Do not commit, push, pull, merge, rebase, reset, stash, delete,
or change ignore rules unless I explicitly approve each action.
```
