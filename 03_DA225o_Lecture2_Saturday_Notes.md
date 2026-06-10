# DA 225o Deep Learning (Summer 2026) — Lecture 2 Notes (Saturday Session)

**Course:** DA 225o Deep Learning  
**Session:** Saturday Session (Lecture 2)  
**Institution:** Indian Institute of Science (IISc), Bangalore  
**Department:** Computational and Data Sciences (CDS)  
**Instructor:** Prof. Deepak Subramani  
**Lecture Duration:** ~2 hours 40 minutes  

---

## Table of Contents

1. [Recap & Context Setting — Vibe Coding vs Specification-Driven Development](#1-recap--context-setting--vibe-coding-vs-specification-driven-development)
2. [History of IDEs and the Rise of AI-Assisted Coding](#2-history-of-ides-and-the-rise-of-ai-assisted-coding)
3. [Software Engineering ≠ Coding — The "Data Plumber" Reality](#3-software-engineering--coding--the-data-plumber-reality)
4. [Specification-Driven Development (SDD) — The Full Framework](#4-specification-driven-development-sdd--the-full-framework)
5. [The SDD Workflow Loop — Spec → Plan → Implement → Verify → Iterate](#5-the-sdd-workflow-loop--spec--plan--implement--verify--iterate)
6. [The Mental Model Shift — Architect vs Contractor](#6-the-mental-model-shift--architect-vs-contractor)
7. [The Power of SDD — Why It Changes Everything](#7-the-power-of-sdd--why-it-changes-everything)
8. [Specification Evolution — Never Patch, Always Evolve](#8-specification-evolution--never-patch-always-evolve)
9. ["What is a Bug?" — A Philosophical Deep Dive](#9-what-is-a-bug--a-philosophical-deep-dive)
10. [What is Agentic AI?](#10-what-is-agentic-ai)
11. [The Agentic Loop — Three Phases of Autonomous AI](#11-the-agentic-loop--three-phases-of-autonomous-ai)
12. [Tool Calling — How LLMs Act on the World](#12-tool-calling--how-llms-act-on-the-world)
13. [Claude Code — Live Demo and Setup](#13-claude-code--live-demo-and-setup)
14. [CLAUDE.md — The Memory File](#14-claudemd--the-memory-file)
15. [SPEC.md — Writing the Contract](#15-specmd--writing-the-contract)
16. [Token Management and Cost Awareness](#16-token-management-and-cost-awareness)
17. [Skills vs Commands — Claude Code's Extension System](#17-skills-vs-commands--claude-codes-extension-system)
18. [Slash Commands Quick Reference](#18-slash-commands-quick-reference)
19. [Anatomy of a Good Specification — 5 Key Elements](#19-anatomy-of-a-good-specification--5-key-elements)
20. [Anti-Patterns in Specification Writing](#20-anti-patterns-in-specification-writing)
21. [AI Slop — The Silent Danger](#21-ai-slop--the-silent-danger)
22. [SDD Workflow in Practice — The 5 Phases](#22-sdd-workflow-in-practice--the-5-phases)
23. [Think / Think Hard — Extended Reasoning](#23-think--think-hard--extended-reasoning)
24. [Advanced Features — Permissions, Work Trees, Headless Mode](#24-advanced-features--permissions-work-trees-headless-mode)
25. [Where SDD Shines vs Where It Struggles](#25-where-sdd-shines-vs-where-it-struggles)
26. [Research vs Novel Contribution — The MTech Distinction](#26-research-vs-novel-contribution--the-mtech-distinction)
27. [Homework Assignment](#27-homework-assignment)
28. [Key Takeaways & Lecture Rating](#28-key-takeaways--lecture-rating)

---

## 1. Recap & Context Setting — Vibe Coding vs Specification-Driven Development

Prof. Subramani opened by recapping Thursday's lecture and immediately contrasting two paradigms of AI-assisted software development.

### Vibe Coding

The term was popularized by **Andrej Karpathy** — one of the original co-founders of OpenAI and former head of AI at Tesla. His tweet: *"I just see things, say things, run things, and copy-paste things — and it mostly works."*

| Aspect | Vibe Coding |
|--------|-------------|
| **Definition** | You prompt an LLM, get code, run it, see errors, paste errors back, prompt again |
| **Process** | Prompt → Patch → Re-prompt → Patch → ... |
| **Works For** | Small scripts (< 100 lines), personal one-off tools, quick prototypes |
| **Fails For** | Anything beyond ~500 lines, team projects, production systems |
| **Key Problem** | No shared source of truth; no specification; no acceptance criteria |

```
┌─────────────────────────────────────────────────────────────┐
│                    VIBE CODING CYCLE                         │
│                                                             │
│    ┌──────────┐     ┌──────────┐     ┌──────────┐          │
│    │  Prompt  │────►│   LLM    │────►│  Code    │          │
│    │  (vague) │     │ generates│     │  output  │          │
│    └──────────┘     └──────────┘     └────┬─────┘          │
│                                           │                 │
│                                      ┌────▼─────┐          │
│                                      │  Run it  │          │
│                                      └────┬─────┘          │
│                                           │                 │
│                           ┌───────────────┼──────────┐     │
│                           │ Error?        │ Works?   │     │
│                           ▼               ▼          │     │
│                     ┌──────────┐   ┌──────────┐     │     │
│                     │  Paste   │   │  Ship it │     │     │
│                     │  error   │   │  (pray)  │     │     │
│                     │  back    │   └──────────┘     │     │
│                     └────┬─────┘                     │     │
│                          │                           │     │
│                          └───────────────────────────┘     │
│                        (repeat until frustration)           │
└─────────────────────────────────────────────────────────────┘
```

> **Prof's Warning:** *"When Karpathy says vibe coding works, remember he has 30 years of software engineering experience. His 'vibes' are informed vibes. Your vibes are uninformed vibes."*

### The Scalability Problem

Vibe coding breaks down because:
1. **No single source of truth** — the "spec" is scattered across chat messages
2. **Context window fills up** — LLM loses earlier instructions as conversation grows
3. **Patches upon patches** — code quality degrades with each fix-on-fix
4. **No acceptance criteria** — how do you know when it's "done"?

---

## 2. History of IDEs and the Rise of AI-Assisted Coding

Prof. Subramani gave a brief history of code completion and how we arrived at AI-assisted coding:

| Era | Tool/Feature | What It Did |
|-----|-------------|-------------|
| **Pre-2000s** | Text editors (vi, Emacs) | No completion, no intelligence |
| **2000s** | Java IDEs (Eclipse, IntelliJ) | Method completion, syntax highlighting, refactoring |
| **2015** | VS Code launch | Lightweight, extensible, language server protocol |
| **2021** | GitHub Copilot | LLM-powered inline code suggestions (first mainstream AI completion) |
| **2023–24** | Cursor, Windsurf | VS Code forks with deeper LLM integration (agentic editing) |
| **2025** | Claude Code, Codex CLI | Terminal-first agentic coding — the LLM is the driver, not just autocomplete |

> **Key Insight:** The evolution is from "IDE helps you type faster" → "IDE suggests code" → "AI writes code you review" → "AI is the developer, you are the architect."

### Cursor and Windsurf

- Both are **forks of VS Code** (open-source base)
- They added deeper AI integration: multi-file editing, codebase-aware context, agent mode
- Prof. noted that VS Code itself has been catching up with its native Copilot agent mode

---

## 3. Software Engineering ≠ Coding — The "Data Plumber" Reality

A key philosophical point that Prof. Subramani emphasized repeatedly:

> **"Coding is maybe 20% of software engineering. The other 80% is plumbing — connecting systems, managing data flow, handling edge cases, writing tests, setting up CI/CD."**

### The Data Plumber Analogy

In data science and ML projects, a huge portion of work is:

| Activity | % of Time (Prof's estimate) |
|----------|---------------------------|
| Data collection & cleaning | 30–40% |
| Pipeline engineering (ETL) | 20–25% |
| Model architecture & training | 10–15% |
| Testing & validation | 10–15% |
| Deployment & monitoring | 10–15% |
| Actual "novel" model coding | 5–10% |

> **Anecdote (Shaadi.com):** Prof. Subramani shared a joke about data warehousing: *"A student got excited about their ML project, but spent 90% of the time building data pipelines. They became a data plumber, not a data scientist."* The real-world lesson: most engineering work is **integration**, not algorithm development.

### Why This Matters for SDD

If 80%+ of the work is plumbing/boilerplate, then LLMs can handle that 80%. But **you must specify exactly what the plumbing should do** — hence the need for rigorous specifications.

---

## 4. Specification-Driven Development (SDD) — The Full Framework

### The Core Philosophy

| Principle | Description |
|-----------|-------------|
| **SPEC.md is the single source of truth** | Everything the system does is defined in this document |
| **Written BEFORE code** | You think first, write spec, then hand to the AI to implement |
| **Defines acceptance criteria** | Measurable, testable conditions for "done" |
| **AI implements, human reviews** | The AI is the contractor; you are the architect |

### Why a Spec Before Code?

Traditional workflow:
```
Think vaguely → Start coding → Discover requirements → Refactor → Discover more requirements → ...
```

SDD workflow:
```
Think rigorously → Write complete spec → AI implements spec → Test against acceptance criteria → Done
```

### SPEC.md vs Traditional Requirements Docs

| Feature | Traditional Requirements | SPEC.md (SDD) |
|---------|------------------------|----------------|
| **Format** | Word doc, Confluence page, Jira tickets | Markdown in the repo |
| **Audience** | Human developers | AI agent + human reviewer |
| **Granularity** | Feature-level | Implementation-level (shapes, configs, file paths) |
| **Versioned** | Maybe (often not) | Always (git-tracked) |
| **Living doc** | Rarely updated after writing | Continuously evolved |

---

## 5. The SDD Workflow Loop — Spec → Plan → Implement → Verify → Iterate

```
┌──────────────────────────────────────────────────────────────────┐
│                     SDD WORKFLOW LOOP                             │
│                                                                  │
│     ┌──────────┐     ┌──────────┐     ┌─────────────┐          │
│     │  Write   │────►│  Create  │────►│  Implement  │          │
│     │ SPEC.md  │     │ PLAN.md  │     │  (AI does   │          │
│     │          │     │ (steps)  │     │   the code) │          │
│     └──────────┘     └──────────┘     └──────┬──────┘          │
│          ▲                                    │                  │
│          │                               ┌────▼─────┐          │
│          │                               │  Verify  │          │
│          │                               │  (tests, │          │
│          │                               │  review) │          │
│          │                               └────┬─────┘          │
│          │                                    │                  │
│          │           ┌──────────┐        ┌────▼─────┐          │
│          │           │  Fix the │◄───NO──│ Passes?  │          │
│          └───────────│  SPEC    │        └────┬─────┘          │
│                      └──────────┘             │ YES             │
│                                          ┌────▼─────┐          │
│                                          │  Accept  │          │
│                                          │  & Ship  │          │
│                                          └──────────┘          │
└──────────────────────────────────────────────────────────────────┘
```

### PLAN.md

The PLAN.md is generated by the AI (Claude) after reading SPEC.md:
- It breaks the spec into numbered, sequential implementation steps
- Each step is small enough to implement and test independently
- The human reviews the plan before implementation begins
- Think of it as the contractor's project schedule

### The Key Difference from Agile

| Agile | SDD |
|-------|-----|
| Stories evolve during sprint | Spec is complete before implementation starts |
| Developer interprets requirements | AI follows spec literally |
| Bugs found in testing → patch code | Bugs found → check if spec bug or implementation bug |
| Velocity measured in story points | Velocity measured in tokens spent |

---

## 6. The Mental Model Shift — Architect vs Contractor

### The Interior Design Analogy

Prof. Subramani used a vivid analogy:

> **"When you renovate your house, you hire an interior designer. You tell them: 'I want a modern kitchen with an island, white marble countertops, and enough storage for a family of 4.' You don't tell them which screws to use. You also don't just say 'make it nice.'"**

The same applies to SDD:

| Role | Human (You) | AI (Claude) |
|------|-------------|-------------|
| **Analogy** | Interior designer / Architect | Contractor / Builder |
| **Responsibility** | Define WHAT and WHY | Figure out HOW |
| **Artifact** | SPEC.md | Code + Tests |
| **Judgment** | Accept / Reject / Rewind | Execute faithfully |

### The Three Commitments

To make SDD work, Prof. listed three commitments every developer must make:

1. **Write airtight specifications** — no ambiguity, no hand-waving
2. **Define correct acceptance criteria** — measurable, testable, binary (pass/fail)
3. **Review every diff** — never blindly accept what the AI produces

> **"If you don't review diffs, you deserve what you get."** — Prof. Subramani

---

## 7. The Power of SDD — Why It Changes Everything

### Key Benefits

| Benefit | Explanation |
|---------|-------------|
| **Disposable code** | If implementation is wrong, throw it away and re-implement from spec. The spec is the asset, not the code. |
| **Rapid restart** | What took an epic (weeks) now takes 2 hours because the AI can re-implement from scratch |
| **Product manager velocity** | A PM can refine specs and have working prototypes within hours, not sprints |
| **Version control of intent** | Git history of SPEC.md shows *why* decisions were made, not just what code changed |
| **Onboarding** | New team members read the spec, not the code. The spec is human-readable. |

### The Epiphany

> **"The moment you realize that code is disposable but specifications are permanent, you've understood SDD."**

Previously, developers would spend weeks writing code they were emotionally attached to. With SDD:
- Code is generated in minutes
- If it's wrong, throw it away
- Re-generate from the (corrected) spec
- No sunk cost fallacy

---

## 8. Specification Evolution — Never Patch, Always Evolve

### The Anti-Pattern: Patching

```
Bad:  Bug found → Patch the code → Hope it doesn't break something else
```

### The SDD Way: Evolve the Spec

```
Good: Bug found → Is it a spec bug or implementation bug?
      → If spec bug: Update SPEC.md → Re-implement
      → If implementation bug: Tell AI to fix against existing spec
```

### Git History of Specs

- SPEC.md is version-controlled like any other file
- Git blame shows who changed what requirement and when
- You can diff spec versions to understand requirement evolution
- If a new spec contradicts an older one, you explicitly tell the AI which takes precedence

> **Student Question:** *"If a newer spec contradicts an older spec, how does the AI know?"*  
> **Prof's Answer:** *"You tell it. The AI doesn't magically know. You update the spec and point the AI at the updated version. Maintain git history so you can always go back."*

---

## 9. "What is a Bug?" — A Philosophical Deep Dive

Prof. Subramani led an interesting philosophical discussion on what constitutes a "bug" in the SDD paradigm:

### Three Categories of Bugs

| Bug Type | Definition | Example | Who Fixes? |
|----------|-----------|---------|------------|
| **Spec Bug** | The specification itself is wrong or incomplete | Spec says "input is always positive" but negative inputs are valid | Human (update spec) |
| **Implementation Bug** | The code doesn't match the spec | Spec says "sort ascending" but code sorts descending | AI (re-implement against spec) |
| **Upstream Bug** | External dependency has a bug | Library function returns wrong result | Human (workaround in spec or report upstream) |

### Key Insight

> **"In SDD, most bugs are spec bugs, not implementation bugs. The AI is remarkably good at implementing what you tell it. The problem is usually that you told it the wrong thing."**

### The Fortran Anecdote

Prof. shared a classic computer science anecdote: A Fortran program had a bug because someone typed a comma instead of a period in a DO loop (`DO 10 I = 1, 3` vs `DO 10 I = 1. 3`). The compiler silently created a variable called `DO10I` and assigned it `1.3`. The moral: in SDD, this would be an implementation detail the AI handles; you'd never write that line.

---

## 10. What is Agentic AI?

Prof. Subramani posed this as an interactive question to the class, then refined the definition from student responses.

### Student Responses (Anonymized)

- *"AI that can take actions on its own"*
- *"AI that has tools and can use them"*
- *"AI with a goal that it works towards autonomously"*
- *"AI that can reason about what to do next"*

### Prof's Definition

> **Agentic AI = An AI system that autonomously pursues goals by combining reasoning, tool use, and execution in a loop — with the ability to observe results and adjust its approach.**

### Key Properties of Agentic AI

| Property | Description |
|----------|-------------|
| **Goal-directed** | Has a clear objective to accomplish |
| **Autonomous** | Can take actions without human intervention at each step |
| **Tool-using** | Can invoke external tools (file system, APIs, shell commands) |
| **Reasoning** | Can plan, break down tasks, and decide next steps |
| **Self-correcting** | Observes results and adjusts approach when things fail |
| **Looping** | Operates in a continuous gather→act→verify cycle |

### Physical World vs Software World

| Domain | Example | Agent Type |
|--------|---------|-----------|
| **Physical World** | Robot folding laundry | VLA (Vision-Language-Action) model |
| **Physical World** | Self-driving car | Perception → Planning → Control pipeline |
| **Software World** | Claude Code writing a program | LLM + tool calling in a loop |
| **Software World** | AI scheduling meetings from email | LLM + calendar API + email API |

> **Key Distinction:** In the physical world, agentic AI uses VLA models (Vision-Language-Action) that convert visual perception into physical actions. In the software world, agentic AI uses LLMs with tool-calling capabilities.

---

## 11. The Agentic Loop — Three Phases of Autonomous AI

This is the core architecture behind every agentic AI system:

```
┌──────────────────────────────────────────────────────────────────┐
│                      THE AGENTIC LOOP                            │
│                                                                  │
│    ┌─────────────────────┐                                      │
│    │  1. GATHER CONTEXT  │                                      │
│    │  • Read files        │                                      │
│    │  • Search codebase   │                                      │
│    │  • Read documentation│                                      │
│    │  • Examine errors    │                                      │
│    └─────────┬───────────┘                                      │
│              │                                                   │
│              ▼                                                   │
│    ┌─────────────────────┐                                      │
│    │  2. TAKE ACTION     │                                      │
│    │  • Write code        │                                      │
│    │  • Edit files        │                                      │
│    │  • Run commands      │                                      │
│    │  • Create files      │                                      │
│    └─────────┬───────────┘                                      │
│              │                                                   │
│              ▼                                                   │
│    ┌─────────────────────┐                                      │
│    │  3. VERIFY RESULTS  │                                      │
│    │  • Run tests         │                                      │
│    │  • Check output      │                                      │
│    │  • Validate behavior │                                      │
│    │  • Compare to spec   │                                      │
│    └─────────┬───────────┘                                      │
│              │                                                   │
│              ▼                                                   │
│    ┌─────────────────────┐                                      │
│    │  GOAL MET?          │──── YES ──► DONE                     │
│    │                     │                                      │
│    └─────────┬───────────┘                                      │
│              │ NO                                                │
│              └──────────────────────────────────┐               │
│                                                  │               │
│              ┌───────────────────────────────────┘               │
│              │                                                   │
│              └──► Back to Step 1 (GATHER CONTEXT)               │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### Context Engineering vs Prompt Engineering

Prof. made an important distinction:

| Concept | Definition |
|---------|-----------|
| **Prompt Engineering** | Crafting the right words to get a good response from an LLM (single turn) |
| **Context Engineering** | Managing what information is available to the agent across multiple turns — what it remembers, what files it has read, what tools it can call |

> **"Prompt engineering is dead. Context engineering is what matters now. The agent needs the RIGHT context at the RIGHT time — too little and it hallucinates, too much and it gets confused."**

---

## 12. Tool Calling — How LLMs Act on the World

### The Fundamental Insight

> **"Claude can ONLY generate text. It cannot read files, run code, or browse the internet. Everything it 'does' is through tool calls — structured text that a scaffold program executes."**

### How Tool Calling Works

```
┌───────────────────────────────────────────────────────────────┐
│                     TOOL CALLING FLOW                          │
│                                                               │
│  ┌──────────┐     ┌───────────────┐     ┌─────────────────┐ │
│  │  Human   │────►│    CLAUDE     │────►│  Structured     │ │
│  │  Prompt  │     │   (LLM)      │     │  Tool Call      │ │
│  └──────────┘     │              │     │  (JSON output)  │ │
│                    │  Generates   │     └────────┬────────┘ │
│                    │  text only   │              │           │
│                    └──────────────┘              ▼           │
│                                        ┌─────────────────┐  │
│                                        │   SCAFFOLD      │  │
│                                        │   (harness      │  │
│                                        │    program)     │  │
│                                        │   Executes the  │  │
│                                        │   tool call     │  │
│                                        └────────┬────────┘  │
│                                                 │            │
│                                                 ▼            │
│                                        ┌─────────────────┐  │
│                                        │   RESULT        │  │
│                                        │   fed back to   │  │
│                                        │   Claude as     │  │
│                                        │   text context  │  │
│                                        └─────────────────┘  │
└───────────────────────────────────────────────────────────────┘
```

### Example Tool Calls

| Tool | What It Does | Example |
|------|-------------|---------|
| `read_file` | Reads a file from disk | `read_file("src/model.py")` |
| `write_file` | Writes/creates a file | `write_file("src/train.py", content)` |
| `run_command` | Executes a shell command | `run_command("python train.py")` |
| `search_files` | Searches codebase for patterns | `search_files("def forward")` |
| `list_directory` | Lists files in a directory | `list_directory("src/")` |

### Why Anthropic's Models Excel at Tool Calling

> **"Anthropic invested heavily in post-training for tool use. Claude's tool calling is exceptionally reliable because they trained specifically on tool-use patterns — when to call which tool, how to interpret results, when to try a different approach."**

The scaffold (harness) is the program that:
1. Sends the prompt to Claude
2. Receives Claude's response (which may include tool calls)
3. Executes the tool calls
4. Sends the results back to Claude
5. Repeats until Claude says it's done

---

## 13. Claude Code — Live Demo and Setup

Prof. Subramani did a live demo of Claude Code in the terminal. Here's the complete walkthrough:

### Installation and Setup

```bash
# Install Claude Code (requires Node.js)
npm install -g @anthropic-ai/claude-code

# Navigate to project directory
cd ~/mnist-sdd-project

# Launch Claude Code
claude
```

### First-Time Setup: `/init`

The `/init` command:
1. Scans the entire codebase (reads all files)
2. Creates a `CLAUDE.md` file with project conventions
3. Identifies languages, frameworks, build tools
4. Sets up standing instructions

> **Prof's Note:** *"/init is expensive — it reads every file. For a large codebase, this costs real tokens. But it's a one-time cost and the resulting CLAUDE.md is invaluable."*

### Key Slash Commands Demonstrated

| Command | Purpose |
|---------|---------|
| `/init` | Initialize project — scan codebase, create CLAUDE.md |
| `/help` | Show all available commands |
| `/usage` | Show token usage and cost for current session |
| `/context` | Show what's currently in the context window |
| `/clear` | Clear conversation history (nuclear option) |
| `/compact` | Compress conversation history to save tokens |
| `/diff` | Show all changes made in this session |
| `/memory` | Open CLAUDE.md for editing |
| `/review` | Request Claude to review its own changes |
| `/export` | Export conversation history to a file |
| `/skills` | List available skills |

### The `!` Shell Mode

Typing `!` followed by a command runs it directly in the shell:

```
> ! ls -la
> ! python train.py
> ! git status
```

> This lets you run quick shell commands without leaving the Claude Code session.

### Usage Stats Example

After running `/usage`, the prof showed:
```
Model: Claude Sonnet 4.6
Input tokens: ~45,000
Output tokens: ~12,000
Estimated cost: $0.23
```

> **Prof:** *"Keep an eye on this. Each session costs real money. Token efficiency matters."*

---

## 14. CLAUDE.md — The Memory File

### What is CLAUDE.md?

CLAUDE.md is Claude Code's **persistent memory** — a markdown file that is loaded into context at the start of every session. It contains:
- Project conventions and coding style
- Standing instructions (always do X, never do Y)
- Technology stack information
- Testing requirements
- Build and deployment commands

### Three Levels of CLAUDE.md

| Level | Location | Scope | When Loaded |
|-------|----------|-------|-------------|
| **Global** | `~/.claude/CLAUDE.md` | All projects on this machine | Every session |
| **Project** | `./CLAUDE.md` (project root) | This project only | When working in this project |
| **Subdirectory** | `./src/CLAUDE.md` | This subdirectory only | When working in files under this path |

```
┌──────────────────────────────────────────────────┐
│              CLAUDE.md HIERARCHY                  │
│                                                  │
│  ~/.claude/CLAUDE.md  (GLOBAL)                   │
│     │  "Always use type hints in Python"         │
│     │  "Prefer pytest over unittest"             │
│     │                                            │
│     └──► ./CLAUDE.md  (PROJECT)                  │
│          │  "This is a PyTorch project"          │
│          │  "Run tests with: pytest utests/"     │
│          │  "Use Black for formatting"           │
│          │                                       │
│          └──► ./src/CLAUDE.md  (SUBDIRECTORY)    │
│               │  "All model classes inherit      │
│               │   from BaseModel"                │
│               │  "Use factory pattern for        │
│               │   layer creation"                │
│                                                  │
│  All three are merged and loaded into context    │
│  at session start (most specific wins)           │
└──────────────────────────────────────────────────┘
```

### What to Put in CLAUDE.md

| Category | Examples |
|----------|---------|
| **Conventions** | "Use snake_case for functions", "Use type hints everywhere" |
| **Standing instructions** | "Always run pytest after editing Python files", "Never use print() for logging" |
| **Project info** | "This is a PyTorch 2.x project targeting CUDA 12.1" |
| **Build commands** | "Build with: make all", "Test with: pytest -v" |
| **Architecture** | "Models go in src/models/, data loaders in src/data/" |

### Why Prof. Edited CLAUDE.md Manually

> **"I could ask Claude to update CLAUDE.md, but that costs tokens. For simple text edits, just open the file in your editor and type. Save your tokens for actual coding work."**

> **Student Question:** *"Can it take context from multiple repositories?"*  
> **Prof's Answer:** *"Yes, through CLAUDE.md. You can reference other repos, include paths, or add instructions about cross-repo dependencies. CLAUDE.md is your way to inject any context."*

---

## 15. SPEC.md — Writing the Contract

### Live Demo: Creating a SPEC.md for MNIST

Prof. demonstrated creating a spec for an MNIST digit classifier. The spec was generated via a prompt to Claude Code:

```
Create a SPEC.md for an MNIST handwritten digit classifier with the following requirements:
- PyTorch implementation
- MLP architecture: 784 → 100 → 100 → 10
- Training with SGD optimizer
- Achieves > 95% test accuracy
- Clean data pipeline with proper train/test splits
```

### SPEC.md Skeleton (as created in class)

```markdown
# SPEC.md — MNIST Handwritten Digit Classifier

## 1. Problem Statement
Build a neural network that classifies 28×28 grayscale images of handwritten
digits (0–9) using the MNIST dataset.

## 2. Input / Output Format
- **Input:** 28×28 grayscale image (flattened to 784-dim vector)
- **Output:** Predicted digit class (0–9), confidence scores for all 10 classes

## 3. Architecture
- Multi-Layer Perceptron (MLP)
- Layer 1: Linear(784, 100) + ReLU
- Layer 2: Linear(100, 100) + ReLU
- Layer 3: Linear(100, 10) + Softmax (output)

## 4. Data Pipeline
- Download MNIST from torchvision.datasets
- Normalize pixel values to [0, 1]
- DataLoader with batch_size=64, shuffle=True for training
- Standard train/test split (60,000 / 10,000)

## 5. Training Pipeline
- Loss function: CrossEntropyLoss
- Optimizer: SGD(lr=0.01, momentum=0.9)
- Epochs: 20
- Log training loss every 100 batches
- Evaluate on test set after each epoch

## 6. Inference
- Load saved model from checkpoint
- Accept single image or batch
- Return predicted class and confidence scores

## 7. Hyperparameter Tuning
- Learning rates to try: [0.001, 0.01, 0.1]
- Momentum values: [0.0, 0.5, 0.9]
- Hidden layer sizes: [50, 100, 200]

## 8. Configuration Schema
- All hyperparameters in a config.yaml file
- No hardcoded values in source code

## 9. Output Files
- src/model.py — Model architecture
- src/train.py — Training loop
- src/evaluate.py — Evaluation script
- src/data.py — Data loading pipeline
- config.yaml — Hyperparameter configuration
- README.md — Usage instructions

## 10. Acceptance Criteria
- [ ] Model trains without errors
- [ ] Test accuracy > 95% after 20 epochs
- [ ] All hyperparameters configurable via config.yaml
- [ ] Training logs show decreasing loss
- [ ] Model checkpoint saved and loadable
- [ ] Inference works on single image input

## 11. Open Questions
- Should we add dropout for regularization?
- Should we support GPU training?
```

---

## 16. Token Management and Cost Awareness

Prof. Subramani dedicated significant time to token economics:

### Token Usage Concepts

| Concept | Description |
|---------|-------------|
| **Input tokens** | Everything sent to the model (prompt + context + CLAUDE.md + file contents) |
| **Output tokens** | Everything the model generates (code, explanations, tool calls) |
| **Context window** | Maximum tokens the model can hold at once (~200K for Sonnet) |
| **Context utilization** | How much of the window is currently used |

### Key Commands for Token Management

| Command | What It Shows |
|---------|--------------|
| `/usage` | Total tokens used, cost in dollars, model name |
| `/context` | Current context window utilization (how full the window is) |
| `/compact` | Compresses conversation — removes older messages, keeps summaries |
| `/clear` | Nuclear option — wipes entire conversation, starts fresh |

### Cost-Saving Tips from Prof

1. **Edit CLAUDE.md manually** — don't ask Claude to do trivial text edits
2. **Use `/compact` regularly** — prevent context overflow
3. **Keep specs concise** — verbose specs cost more tokens on every turn (they're re-sent each time)
4. **Be specific in prompts** — vague prompts cause multiple rounds of clarification
5. **Use `/clear` when switching tasks** — don't carry stale context

### Rewind Feature

The "rewind" feature lets you undo the agent's last action and try again:
- Reverts file changes
- Rewinds conversation context
- Saves tokens compared to asking the agent to undo its own changes

> **Student Question:** *"By rewinding, you mean discarding changes?"*  
> **Prof's Answer:** *"Not every time. First determine: is this a spec bug or implementation bug? If implementation bug, rewind and let it try again. If spec bug, fix the spec first, then re-implement."*

---

## 17. Skills vs Commands — Claude Code's Extension System

### What Are Skills?

Skills are **reusable instruction files** stored in the `.claude/` directory that Claude can automatically invoke based on natural language triggers.

### What Are Commands?

Commands are the **legacy system** — similar to skills but invoked explicitly with `/` prefix.

### Skills vs Commands Comparison

| Feature | Skills | Commands |
|---------|--------|----------|
| **Invocation** | Automatic (keyword-triggered) | Manual (`/command-name`) |
| **Location** | `.claude/skills/` | `.claude/commands/` |
| **Discovery** | By natural language matching | By explicit name |
| **Priority** | Takes precedence over commands | Lower priority |
| **System** | Newer | Legacy |

### Live Demo: Creating a Git Commit Skill

Prof. created a git-commit skill during the class:

**File: `.claude/skills/git-commit.md`**
```markdown
---
name: git-commit
description: Create a well-formatted git commit
triggers:
  - commit
  - save changes
  - git commit
---

When committing changes:
1. Run `git add -A` to stage all changes
2. Generate a commit message following Conventional Commits format:
   - feat: for new features
   - fix: for bug fixes
   - docs: for documentation changes
   - refactor: for code refactoring
3. Keep the first line under 72 characters
4. Add a body if the change is non-trivial
5. Run `git commit -m "<message>"`
```

### Sharing Skills

> **Student Question:** *"Can we share skills with the team?"*  
> **Prof's Answer:** *"Yes! Skills are just files in the .claude/ directory. Put them in git, and everyone on the team gets them. This is how you standardize AI-assisted workflows across a team."*

---

## 18. Slash Commands Quick Reference

| Command | Category | Description |
|---------|----------|-------------|
| `/init` | Setup | Scan codebase, create CLAUDE.md |
| `/help` | Info | Show all available commands |
| `/usage` | Info | Token usage, cost, model info |
| `/context` | Info | Context window utilization |
| `/clear` | Context | Clear entire conversation history |
| `/compact` | Context | Compress conversation to save tokens |
| `/diff` | Review | Show all file changes in this session |
| `/review` | Review | Ask Claude to self-review its changes |
| `/memory` | Config | Open CLAUDE.md for editing |
| `/permissions` | Config | Configure allowed/denied actions |
| `/skills` | Config | List available skills |
| `/export` | Output | Export conversation history to file |

---

## 19. Anatomy of a Good Specification — 5 Key Elements

Prof. broke down the five essential components of a well-written spec:

### The 5 Elements

```
┌──────────────────────────────────────────────────────────────────┐
│              5 ELEMENTS OF A GOOD SPECIFICATION                  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  1. GOAL                                                 │    │
│  │     One sentence. What are we building?                  │    │
│  │     "Build an MNIST classifier achieving >95% accuracy"  │    │
│  └─────────────────────────────────────────────────────────┘    │
│                          │                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  2. CONSTRAINTS                                          │    │
│  │     Libraries, languages, performance limits             │    │
│  │     "PyTorch only. No TensorFlow. Must train < 5 min"   │    │
│  └─────────────────────────────────────────────────────────┘    │
│                          │                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  3. INPUT / OUTPUT                                       │    │
│  │     Exact shapes, formats, APIs                          │    │
│  │     "Input: [B, 784] float32. Output: [B, 10] softmax"  │    │
│  └─────────────────────────────────────────────────────────┘    │
│                          │                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  4. ACCEPTANCE CRITERIA                                  │    │
│  │     Measurable. Binary pass/fail.                        │    │
│  │     "Test accuracy > 95%. Training loss < 0.1."          │    │
│  └─────────────────────────────────────────────────────────┘    │
│                          │                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  5. OUTPUT FILES                                         │    │
│  │     Explicit list of what gets created                   │    │
│  │     "src/model.py, src/train.py, config.yaml, README.md" │    │
│  └─────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

### Element Details

| # | Element | Key Question | Bad Example | Good Example |
|---|---------|-------------|-------------|--------------|
| 1 | **Goal** | What are we building? | "Create a good model" | "Build an MLP that classifies MNIST digits with >95% test accuracy" |
| 2 | **Constraints** | What are the boundaries? | (none listed) | "PyTorch 2.x, Python 3.10+, no GPU required, train in < 5 minutes on CPU" |
| 3 | **Input/Output** | What goes in, what comes out? | "Takes images, outputs predictions" | "Input: [B, 1, 28, 28] uint8 tensor. Output: [B, 10] float32 probability vector" |
| 4 | **Acceptance Criteria** | How do we know it's done? | "Model should be really good" | "Test accuracy ≥ 95.0% after 20 epochs. Training loss < 0.10. Inference < 10ms per image." |
| 5 | **Output Files** | What files are produced? | (implicit) | "src/model.py, src/train.py, src/evaluate.py, src/data.py, config.yaml, README.md" |

---

## 20. Anti-Patterns in Specification Writing

Prof. solicited examples of bad specs from students and then critiqued them:

### Anti-Pattern 1: Ambiguous Goals

| Student's Example | Why It's Bad |
|-------------------|-------------|
| *"Create a good website for e-commerce"* | What is "good"? What features? What scale? What products? |
| *"Clean up my code base"* | Clean up how? Formatting? Refactoring? Delete dead code? All of the above? |
| *"The model should be really good"* | Define "good" — accuracy? latency? memory? robustness? |

### Anti-Pattern 2: Over-Specifying Implementation Details

> **"Don't tell the contractor which screws to use. Tell them you want a shelf that holds 50kg."**

| Over-Specified | Better |
|---------------|--------|
| "Use a for loop from index 0 to len(data)-1, and inside the loop call data[i].process()" | "Process all items in the dataset" |
| "Create a variable called `temp_buffer` of type `list` and append results" | "Collect intermediate results for batch processing" |

### Anti-Pattern 3: Missing Measurable Criteria

Without measurable criteria, you can never know if the AI succeeded:

| Unmeasurable | Measurable |
|-------------|-----------|
| "Make the code faster" | "Reduce inference latency from 50ms to < 10ms per image" |
| "Improve the model" | "Increase test accuracy from 93% to > 96%" |
| "Handle errors gracefully" | "All API endpoints return proper HTTP error codes (400, 401, 404, 500) with JSON error bodies" |

---

## 21. AI Slop — The Silent Danger

### Definition

> **"AI Slop is content that looks professional and polished to an inexperienced person but is garbage to an expert."**

### The Misinformation Experiment

Prof. Subramani described a psychological phenomenon:

| Format | Perceived Trustworthiness | Actual Quality |
|--------|--------------------------|----------------|
| Handwritten notes (messy) | Low | Could be high or low |
| Typed document (formatted) | High | Could be high or low |
| AI-generated (polished) | Very High | **Often low — AI Slop** |

> **"Humans have a cognitive bias: well-formatted content feels more trustworthy. AI generates beautifully formatted garbage. This is dangerous."**

### Why AI Slop is Dangerous in SDD

1. **Spec looks complete** — AI can generate a spec that looks thorough but has subtle logical flaws
2. **Code looks clean** — AI generates well-formatted code that may have incorrect logic
3. **Tests look comprehensive** — AI can write tests that pass but don't actually test the right things
4. **You might accept without proper review** — the polished appearance creates false confidence

### How to Fight AI Slop

| Strategy | Action |
|----------|--------|
| **Review every diff** | Don't trust the appearance; read the actual logic |
| **Run the tests yourself** | Don't trust that "all tests passed" |
| **Question the spec** | Ask: "Is this actually what I want?" |
| **Be an expert** | Domain knowledge is your defense against slop |
| **Challenge assumptions** | If something looks too good, it probably is |

---

## 22. SDD Workflow in Practice — The 5 Phases

Prof. Subramani laid out the practical day-to-day workflow of SDD:

### Phase 1: Write the Spec

```
You → Write SPEC.md
    → Define goal, constraints, I/O, acceptance criteria, output files
    → Git commit the spec
```

### Phase 2: Plan

```
You → "Read SPEC.md and create a PLAN.md with step-by-step implementation"
Claude → Generates PLAN.md with numbered steps
You → Review and approve the plan
```

### Phase 3: Implement (Phase by Phase)

```
You → "Implement step 1 of PLAN.md"
Claude → Writes code for step 1
You → Review diff → Approve or rewind
You → "Implement step 2 of PLAN.md"
...
```

### Phase 4: Verify

```
You → "Run all tests"
Claude → Executes test suite
You → Check results against acceptance criteria
```

### Phase 5: Iterate (Fix the Spec, Not the Code)

```
If tests fail:
  → Is it a spec bug? → Update SPEC.md → Re-implement
  → Is it an implementation bug? → Rewind → Let Claude retry
  → Is it an upstream bug? → Document workaround in spec
```

### The 5-Phase Diagram

```mermaid
flowchart LR
    subgraph "Phase 1"
        S["Write SPEC.md"]
    end
    subgraph "Phase 2"
        P["Create PLAN.md"]
    end
    subgraph "Phase 3"
        I["Implement<br>(step by step)"]
    end
    subgraph "Phase 4"
        V["Verify<br>(run tests)"]
    end
    subgraph "Phase 5"
        IT["Iterate<br>(fix spec or rewind)"]
    end
    
    S --> P --> I --> V --> IT
    IT -->|spec bug| S
    IT -->|impl bug| I
```

---

## 23. Think / Think Hard — Extended Reasoning

Claude Code supports extended reasoning modes:

| Mode | What It Does |
|------|-------------|
| **Default** | Normal response — fast, concise |
| **Think** | Claude "thinks" before responding — shows reasoning chain, takes longer |
| **Think Hard** | Maximum reasoning effort — longest, most tokens, deepest analysis |

### Prof's Skepticism

> **"I'm skeptical of 'think hard.' It consumes significantly more tokens. The frontier labs have a dual objective: make the model better AND sell more compute. Think/think hard is great for the token bill."**

### When to Use Extended Thinking

| Scenario | Recommended Mode |
|----------|-----------------|
| Simple code generation | Default |
| Debugging a tricky issue | Think |
| Complex architectural decisions | Think |
| Novel algorithm design | Think Hard |
| Everyday boilerplate | Default (save tokens) |

---

## 24. Advanced Features — Permissions, Work Trees, Headless Mode

### `--dangerously-skip-permissions`

```bash
claude --dangerously-skip-permissions
```

- Skips all permission prompts (file writes, command execution)
- **Prof's Warning:** *"Never use this on production systems. Useful for demos and throwaway projects only."*
- The AI can modify any file and run any command without asking

### Work Trees

- Git work trees let you run multiple Claude sessions on the same repo simultaneously
- Each work tree is an independent working directory
- Useful for parallel experimentation: "Try approach A in tree 1, approach B in tree 2"

### Headless Mode

- Run Claude Code without interactive terminal (in CI/CD pipelines)
- Pass instructions as arguments
- Returns structured output (JSON/JSONL)

### JSONL Audit Logs

- Every interaction is logged in JSONL format
- Contains: timestamp, prompt, response, tool calls, results
- Useful for: debugging, reproducibility, cost tracking, compliance

> **"The audit log is your record of truth. If something goes wrong, you can trace exactly what the AI did and why."**

---

## 25. Where SDD Shines vs Where It Struggles

### Where SDD Shines

| Category | Examples |
|----------|---------|
| **Greenfield projects** | New app from scratch — AI can scaffold everything |
| **Boilerplate-heavy work** | REST APIs, CRUD operations, data pipelines, ETL |
| **Refactoring** | Rename variables, restructure modules, migrate APIs |
| **Testing** | Generate unit tests, integration tests, edge case coverage |
| **Documentation** | README, API docs, inline comments, architecture docs |
| **Standard patterns** | MVC, factory, observer — well-known patterns the AI has seen millions of times |

### Where SDD Struggles

| Category | Why |
|----------|-----|
| **Novel algorithms** | If the algorithm doesn't exist in the training data, the AI can't implement it |
| **New architectures** | Designing a genuinely new neural network architecture requires human insight |
| **Deep mathematics** | Complex proofs, novel optimization methods, theoretical analysis |
| **Numerical instabilities** | Subtle floating-point issues that require deep expertise to diagnose |
| **Cutting-edge research** | If it's truly novel (never been published), the AI has no reference |

### The Key Distinction

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│   Things the COMMUNITY knows     Things NOBODY knows         │
│   but YOU don't know             (novel research)            │
│                                                              │
│   ┌──────────────────────┐      ┌──────────────────────┐   │
│   │  AI CAN HELP         │      │  AI CANNOT HELP      │   │
│   │                      │      │                      │   │
│   │  • Standard patterns │      │  • New theorems      │   │
│   │  • Known algorithms  │      │  • Novel architectures│   │
│   │  • Existing APIs     │      │  • Unpublished methods│   │
│   │  • Best practices    │      │  • Original proofs   │   │
│   └──────────────────────┘      └──────────────────────┘   │
│                                                              │
│   "Personal research"            "Novel contribution"        │
│   (learning what exists)         (creating what doesn't)     │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 26. Research vs Novel Contribution — The MTech Distinction

Prof. Subramani made an important distinction for MTech students:

### Two Types of "Research"

| Type | Definition | AI's Role |
|------|-----------|-----------|
| **Personal Research** | You don't know something, but the community does | AI is incredibly helpful — it knows everything the community knows |
| **Novel Contribution** | Nobody knows this — you're creating new knowledge | AI can't help with the core novelty, but can help with surrounding infrastructure |

### For MTech Projects

> **"Your MTech project should ideally be a novel contribution. If an LLM can do your entire project, it's not research — it's engineering. Use the AI for the 80% (plumbing, testing, documentation) and invest your human intelligence in the 20% that is truly novel."**

### The Ideal Split

```
MTech Project Time Allocation:
├── Novel contribution (you)          → 20-30%
│   ├── Problem formulation
│   ├── Novel algorithm/architecture design
│   └── Experimental insight & analysis
│
└── Engineering work (AI-assisted)    → 70-80%
    ├── Data pipeline
    ├── Training infrastructure
    ├── Baseline implementations
    ├── Testing framework
    ├── Documentation & paper writing
    └── Visualization & plotting
```

---

## 27. Homework Assignment

### Requirements

Students must:

1. **Install Claude Code** — Set up on their development machine
2. **Create an MNIST Classifier Project** using full SDD workflow:
   - Write SPEC.md first
   - Generate PLAN.md
   - Implement phase by phase
   - Verify against acceptance criteria
3. **Submit the following artifacts:**

| Artifact | Description |
|----------|-------------|
| `CLAUDE.md` | The project's memory file (as created by `/init` and manually edited) |
| `Conversation history` | Exported via `/export` — the full conversation with Claude Code |
| `SPEC.md` | The specification document |
| `Final product` | Working code that trains and evaluates the MNIST classifier |

### Grading Criteria

| Criterion | Weight | What's Evaluated |
|-----------|--------|-----------------|
| **Token efficiency** | High | Did you minimize token waste? Did you use `/compact`, `/clear` wisely? |
| **Spec quality** | High | Is the spec complete, unambiguous, with measurable acceptance criteria? |
| **Understanding** | High | Does the conversation show you understood the process, not just copied prompts? |
| **Working product** | Medium | Does the final classifier actually work and meet the spec? |

> **Prof's Warning:** *"I will look at your token usage. If you burned 500K tokens on a simple MNIST classifier, that tells me you were vibe coding, not doing SDD. Efficient specs lead to efficient implementations."*

---

## 28. Key Takeaways & Lecture Rating

### Top 10 Takeaways

1. **Vibe coding is a trap** — works for toys, fails at scale. SDD is the professional alternative.
2. **SPEC.md is the single source of truth** — written before code, defining what "done" looks like.
3. **You are the architect, AI is the contractor** — specify WHAT and WHY, let AI figure out HOW.
4. **Three commitments** — airtight specs, correct acceptance criteria, review every diff.
5. **Code is disposable, specs are permanent** — throw away bad implementations, evolve the spec.
6. **Most bugs are spec bugs** — the AI implements faithfully; the error is usually in what you asked for.
7. **Agentic AI** = goal-directed + autonomous + tool-using + self-correcting, operating in a gather→act→verify loop.
8. **Context engineering > prompt engineering** — manage what the agent knows, not just how you phrase things.
9. **Claude can only generate text** — everything else happens through tool calls executed by a scaffold.
10. **SDD shines for engineering, struggles for novelty** — use AI for the 80% that's plumbing; invest your brain in the 20% that's novel.

### Questions Raised in Class

| # | Question (Anonymized) | Prof's Response |
|---|----------------------|-----------------|
| 1 | By rewinding, you mean discarding changes? | Not always. First check if it's a spec bug or implementation bug. Rewind for implementation bugs; fix spec for spec bugs. |
| 2 | What is a bug in SDD? | Three types: spec bugs (you asked wrong thing), implementation bugs (AI did wrong thing), upstream bugs (dependency issue). |
| 3 | What is agentic AI? | Autonomous, goal-directed AI with tools, reasoning, execution in a loop. Physical world uses VLA; software world uses LLMs + tool calling. |
| 4 | Can Claude Code take context from multiple repos? | Yes, through CLAUDE.md. Reference other repos, include paths, add cross-repo instructions. |
| 5 | If a newer spec contradicts an older one? | You tell the AI explicitly. Maintain git history of specs so you can always trace decisions. |
| 6 | Does creating .md files cost tokens? | Yes, but much less than .docx or other formats. Markdown is token-efficient. |
| 7 | Which model does Claude Code use? | Default is Sonnet 4.6 (shown in `/usage`). Can be configured. |
| 8 | Can we share skills across the team? | Yes — skills are files in `.claude/` directory. Put them in git. |
| 9 | What's the difference between skills and commands? | Same functionality. Skills are newer, auto-invoked by keywords. Commands are legacy, explicitly invoked with `/`. Skills take precedence. |
| 10 | What are examples of ambiguous specs? | "Model should be really good", "create a good website", "clean up my code" — none are measurable. |

---

### Lecture Rating: **8.5 / 10**

| Criterion | Score | Comment |
|-----------|-------|---------|
| **Clarity** | 9/10 | Excellent conceptual build-up: vibe coding → SDD → agentic AI → tool calling → live demo. The architect-contractor metaphor is intuitive and memorable. |
| **Depth** | 8/10 | Strong coverage of the SDD philosophy, agentic loop, tool calling mechanics, and practical Claude Code usage. The three-category bug taxonomy is insightful. |
| **Engagement** | 9/10 | Highly interactive — multiple Q&A rounds, live demo, student-sourced anti-pattern examples. The Fortran anecdote and AI slop discussion kept attention. |
| **Practical Value** | 9/10 | Immediately actionable. Students walked out knowing how to install Claude Code, write a SPEC.md, create skills, and manage tokens. The homework reinforces this. |
| **Structure** | 8/10 | Well-organized progression from theory (what is SDD?) to practice (live demo) to advanced topics (skills, headless mode). Slight tangents on research vs novelty and AI slop were relevant but extended the session. |

**Overall:** A landmark lecture that transitions the class from "understanding AI" to "using AI professionally." The live Claude Code demo grounded abstract concepts in concrete workflow. The SDD framework — spec → plan → implement → verify → iterate — gives students a repeatable, professional process for AI-assisted development. The emphasis on token efficiency and spec quality over raw code output is a mature perspective that distinguishes this course from typical "learn to prompt" tutorials.

---

## Mermaid Diagrams

### Diagram 1: Vibe Coding vs SDD

```mermaid
flowchart TD
    subgraph "Vibe Coding ❌"
        VP["Vague Prompt"] --> LLM1["LLM generates code"]
        LLM1 --> R["Run it"]
        R --> E{"Error?"}
        E -->|Yes| PP["Paste error back"]
        PP --> LLM1
        E -->|No| SHIP["Ship & pray"]
    end
    
    subgraph "SDD ✅"
        SPEC["Write SPEC.md"] --> PLAN["Generate PLAN.md"]
        PLAN --> IMPL["Implement step-by-step"]
        IMPL --> TEST["Run tests"]
        TEST --> CHECK{"Passes acceptance<br>criteria?"}
        CHECK -->|No, spec bug| SPEC
        CHECK -->|No, impl bug| IMPL
        CHECK -->|Yes| ACCEPT["Accept & ship<br>(with confidence)"]
    end
```

### Diagram 2: The Agentic Loop

```mermaid
flowchart TD
    START["User Goal / Prompt"] --> GC["1. GATHER CONTEXT<br>• Read files<br>• Search codebase<br>• Check docs"]
    GC --> TA["2. TAKE ACTION<br>• Write code<br>• Edit files<br>• Run commands"]
    TA --> VR["3. VERIFY RESULTS<br>• Run tests<br>• Check output<br>• Compare to spec"]
    VR --> DONE{"Goal met?"}
    DONE -->|Yes| FIN["Return result<br>to user"]
    DONE -->|No| GC
    
    style GC fill:#4CAF50,color:#fff
    style TA fill:#2196F3,color:#fff
    style VR fill:#FF9800,color:#fff
```

### Diagram 3: Tool Calling Architecture

```mermaid
sequenceDiagram
    participant U as User
    participant S as Scaffold (Harness)
    participant C as Claude (LLM)
    participant T as Tools (File System, Shell, etc.)
    
    U->>S: "Build an MNIST classifier"
    S->>C: Prompt + Context + CLAUDE.md
    C->>S: Tool call: read_file("SPEC.md")
    S->>T: Execute: read SPEC.md
    T->>S: File contents
    S->>C: Tool result: [spec contents]
    C->>S: Tool call: write_file("src/model.py", code)
    S->>T: Execute: write file
    T->>S: Success
    S->>C: Tool result: file written
    C->>S: Tool call: run_command("python -m pytest")
    S->>T: Execute: run tests
    T->>S: Test results
    S->>C: Tool result: all tests passed
    C->>U: "Implementation complete. All tests passing."
```

### Diagram 4: CLAUDE.md Hierarchy

```mermaid
flowchart TD
    G["~/.claude/CLAUDE.md<br>(GLOBAL)<br>• Always use type hints<br>• Prefer pytest"] --> P["./CLAUDE.md<br>(PROJECT)<br>• PyTorch project<br>• Build: make all"]
    P --> SD["./src/CLAUDE.md<br>(SUBDIRECTORY)<br>• Models inherit BaseModel<br>• Factory pattern"]
    
    G --> M["Merged Context<br>(loaded every session)"]
    P --> M
    SD --> M
    M --> C["Claude Code Session"]
    
    style G fill:#E1BEE7,color:#000
    style P fill:#B3E5FC,color:#000
    style SD fill:#C8E6C9,color:#000
    style M fill:#FFE082,color:#000
```

### Diagram 5: Where SDD Shines vs Struggles

```mermaid
quadrantChart
    title SDD Effectiveness by Task Type
    x-axis Low Novelty --> High Novelty
    y-axis Low Complexity --> High Complexity
    quadrant-1 "SDD Struggles"
    quadrant-2 "SDD with Expert Guidance"
    quadrant-3 "SDD Sweet Spot"
    quadrant-4 "Beyond SDD"
    "CRUD APIs": [0.15, 0.3]
    "Data Pipelines": [0.2, 0.5]
    "Unit Tests": [0.1, 0.2]
    "Standard ML Training": [0.3, 0.5]
    "Refactoring": [0.15, 0.6]
    "Documentation": [0.1, 0.15]
    "Novel Architecture": [0.85, 0.8]
    "New Theorem": [0.95, 0.9]
    "Numerical Stability": [0.7, 0.75]
    "Complex Debugging": [0.5, 0.7]
```

### Diagram 6: Bug Taxonomy in SDD

```mermaid
flowchart TD
    BUG["Bug Detected"] --> Q1{"Does the code<br>match the spec?"}
    Q1 -->|"No"| IB["IMPLEMENTATION BUG<br>Code ≠ Spec"]
    Q1 -->|"Yes"| Q2{"Is the spec<br>correct?"}
    Q2 -->|"No"| SB["SPEC BUG<br>Spec is wrong/incomplete"]
    Q2 -->|"Yes"| UB["UPSTREAM BUG<br>External dependency issue"]
    
    IB --> FIX1["Fix: Rewind &<br>re-implement"]
    SB --> FIX2["Fix: Update SPEC.md<br>then re-implement"]
    UB --> FIX3["Fix: Document workaround<br>in spec"]
    
    style IB fill:#2196F3,color:#fff
    style SB fill:#F44336,color:#fff
    style UB fill:#FF9800,color:#fff
```

---

*Notes compiled from DA 225o Deep Learning (Summer 2026) — Saturday Session, Lecture 2*  
*Prof. Deepak Subramani, Indian Institute of Science (IISc), Bangalore*
