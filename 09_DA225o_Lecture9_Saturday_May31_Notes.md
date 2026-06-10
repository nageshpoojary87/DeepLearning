# DA225o Deep Learning — Lecture 9: Agentic AI — Patterns & Architecture
## Saturday, May 31, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Introduction to Agentic AI](#1-introduction-to-agentic-ai)
2. [The Spectrum of Agency](#2-the-spectrum-of-agency)
3. [Three Levels of Autonomy](#3-three-levels-of-autonomy)
4. [Level 1: Augmented LLM](#4-level-1-augmented-llm)
5. [Tool Calling Mechanics](#5-tool-calling-mechanics)
6. [Structuring the LLM Call — 7 Components](#6-structuring-the-llm-call--7-components)
7. [Level 2: Workflow Patterns](#7-level-2-workflow-patterns)
8. [Pattern 1: Prompt Chaining](#8-pattern-1-prompt-chaining)
9. [Pattern 2: Routing](#9-pattern-2-routing)
10. [Pattern 3: Parallelization](#10-pattern-3-parallelization)
11. [Pattern 4: Orchestrator–Worker](#11-pattern-4-orchestratorworker)
12. [Pattern 5: Evaluator–Optimizer](#12-pattern-5-evaluatoroptimizer)
13. [Level 3: Autonomous Agents](#13-level-3-autonomous-agents)
14. [Coding Agent Architecture (Cloud Code)](#14-coding-agent-architecture-cloud-code)
15. [Key Questions from Class](#15-key-questions-from-class)
16. [Lecture Rating](#16-lecture-rating)

---

## 1. Introduction to Agentic AI

- As of 2026, **Agentic AI is the frontier** in AI application development
- Capabilities improve weekly — what was impossible last week becomes possible today
- The field evolves so fast that even the professor missed 20 days (medical emergency) and found **Claude Managed Agents** had been released

### Classical Definition
- Russell & Norvig's AI textbook: *"AI is the study of intelligent agents"*
- We're returning to that original definition — LLMs now control loops of **perception → reasoning → action → observation**

### What Makes Modern Agents Different from Classical Control Systems
- AC thermostat = agent (perceive temp → reason → act → observe) but **deterministic, fixed rules**
- Modern AI agent = **LLM performs dynamic reasoning**, steps are not predetermined

> *"A language model comes in as a control in this loop and can dynamically perceive, reason, and act in steps that were not predetermined. That's the new capability."*

---

## 2. The Spectrum of Agency

```mermaid
graph LR
    A[Fixed Prompt<br/>Single LLM Call] --> B[Augmented LLM<br/>Tools + Memory]
    B --> C[Workflows<br/>Orchestrated<br/>Multi-step Calls]
    C --> D[Autonomous Agents<br/>Open-ended<br/>Goal Pursuit]
    
    style A fill:#e8f5e9
    style B fill:#fff9c4
    style C fill:#ffe0b2
    style D fill:#ffcdd2
```

| Position | Description | Example | Autonomy |
|---|---|---|---|
| **Left** | Fixed prompt, single LLM call | ChatGPT 2022 | Lowest |
| **Left-Center** | Augmented LLM (tools + memory) | Claude.ai, ChatGPT today | Low |
| **Center** | Workflow patterns (orchestrated sequences) | Most production apps (~70%) | Medium |
| **Right** | Fully autonomous agents | Cloud Code, Cursor Agent | Highest |

### Key Trade-off Table

| Dimension | Low Autonomy | High Autonomy |
|---|---|---|
| **Predictability** | High | Low |
| **Cost** | Low | High (token economy) |
| **Flexibility** | Lower (human designs workflow) | Higher (agent decides) |

> *"The less specified your intention and goal is, the more tokens and more agentic requirements are there."*

### Why Specification-Driven Development (SDD) Matters
- SDD brings **predictability** to high-autonomy environments
- Reduces **cost per task** by telling the agent how to navigate
- This is why the course emphasized SDD from the beginning

---

## 3. Three Levels of Autonomy

| Level | Name | Characteristics |
|---|---|---|
| **Level 1** | Augmented LLM | Tool use, memory, structured output; responds to single prompt |
| **Level 2** | Workflow Patterns | Orchestrated sequences of LLM calls; control flow defined by engineer |
| **Level 3** | Autonomous Agents | Open-ended goal pursuit; self-directed loops; dynamic control flow |

### Critical Design Principle
> *"Start at the lowest level that solves your problem. Don't skip steps. Don't start with 6 autonomous agents when Level 1 would suffice."*

Anti-pattern: Jumping to Level 3 multi-agent systems when a simple augmented LLM with tools would work (e.g., waste segregation, basic finance advice).

---

## 4. Level 1: Augmented LLM

An LLM enhanced with **three capabilities**:
1. **Tools** — API calls, web search, code execution, read/write access
2. **Memory** — In-context working memory (CLAUDE.md), external stores (vector DB, BM25), conversation history
3. **Structured Output** — JSON, reliable data extraction

### Key Characteristics
- Still responds to a **single prompt**
- But can **reach beyond its context** through tools
- Solves the "stale information" problem (knowledge cutoff)

---

## 5. Tool Calling Mechanics

```mermaid
sequenceDiagram
    participant User
    participant LLM
    participant Tool
    
    User->>LLM: "What is 3 + 3?"
    Note over LLM: Decides: need calculator tool
    LLM->>Tool: call_calculator(3, 3, "add")
    Note over LLM: Generation pauses
    Tool-->>LLM: Result: 6
    Note over LLM: Result enters context
    LLM-->>User: "The answer is 6"
```

### Key Points
- **The LLM decides** which tool to call — this is where agency begins
- Tool calling is **synchronous** — generation pauses until tool returns
- The **harness/SDK** (Anthropic SDK, LangChain, etc.) manages the tool execution loop
- Parallel tool calls are possible to reduce latency
- Developer must handle: tool failure, empty results, timeouts, schema mismatches

> *"The language model generates a token that says 'call calculator with 3, comma 3'. Then generation pauses, the harness runs the tool, and the result enters the context."*

---

## 6. Structuring the LLM Call — 7 Components

| Component | Description | Cost Behavior |
|---|---|---|
| **1. System Prompt** | Identity, behavior, constraints, available tools | **Fixed cost** — always present |
| **2. User Prompt** | The actual task input from the user | Variable |
| **3. Assistant Turns** | Few-shot examples showing desired output style | Optional |
| **4. Tool Descriptions** | What tools exist & when to call them (from MCP) | Fixed |
| **5. Tool Results** | Observations after tool execution (injected) | Variable |
| **6. Retrieved Context** | External knowledge: vector store, conversation history, summaries | Variable |
| **7. CoT Prefix** | Chain-of-thought prefix to "prime" reasoning style | Optional |

### System Prompt Example
```
You are a research agent.
Use web search to answer questions.
Always cite sources.
```

### Priming Analogy
> *"Like priming a groundwater motor — you give it some water from the outlet side so the machinery has water inside and starts working. Similarly, you kickstart the LLM's reasoning by saying 'think step by step before answering.'"*

### Why Multiple Specialist Agents?
- System prompt is a **sunk cost** (always sent with every call)
- If you pack all specialist contexts into one agent → too much context consumed
- Better to have **specialist agents with focused system prompts** and route to the right one

---

## 7. Level 2: Workflow Patterns

Coordinate multiple LLM calls in a **structured, deterministic way** where **control flow is defined by the engineer**, not by the LLM.

### Five Named Patterns

```mermaid
graph TD
    W[Level 2: Workflow Patterns] --> A[1. Prompt Chaining]
    W --> B[2. Routing]
    W --> C[3. Parallelization]
    W --> D[4. Orchestrator–Worker]
    W --> E[5. Evaluator–Optimizer]
    
    A -.->|Simple| F[70-80% of use cases]
    B -.->|Simple| F
    C -.->|Simple| F
    D -.->|Complex| G[Remaining cases]
    E -.->|Complex| G
```

> *"70-80% of your work can be done by just knowing these 3 patterns: chaining, routing, and parallelization."*

**All patterns are NOT mutually exclusive** — they are **Lego blocks** you can mix and match.

---

## 8. Pattern 1: Prompt Chaining

**When to use**: Each step refines or transforms output from the previous step.

```mermaid
graph LR
    A[Input] --> B[LLM Call 1<br/>e.g., Text-to-SQL]
    B -->|Gate| C[LLM Call 2<br/>e.g., Analysis]
    C -->|Gate| D[Output]
```

### Examples
- Sales query → Retrieve from SQL DB → Analyze (mean, std dev) → Format response
- Marketing copy → Translate → Summarize → Format for different channels

### Gates (Guardrails)
- Programmatic checks between LLM calls
- Types: ethical, legal, hallucination, schema validation
- **Not a separate pattern** — can be inserted anywhere in any workflow

> *"Guardrails are programmatic checks in the harness to see whether the output satisfies the requirements of your application."*

---

## 9. Pattern 2: Routing

**When to use**: User query must be classified to determine which specialist handles it.

```mermaid
graph TD
    A[User Query] --> B[LLM Router<br/>Intent Classification]
    B -->|Intent: SQL| C[LLM Call 1<br/>Text-to-SQL Specialist]
    B -->|Intent: Search| D[LLM Call 2<br/>Web Search Specialist]
    B -->|Intent: Direct| E[LLM Call 3<br/>Direct Response]
```

### Key Characteristics
- **Only one branch runs** per query
- Router can be: rule-based keyword match, simple classifier, or LLM call
- Each specialist has its own **system prompt** optimized for that task
- Very common in **customer-facing applications** (order tracking, refunds, fraud)

### Credit Card Example
- User: "I find an entry I don't recognize on my credit card"
- Router determines intent: **fraud report**
- Routes to fraud specialist → which may itself use chaining or parallelization

---

## 10. Pattern 3: Parallelization

**When to use**: Independent subtasks where latency matters.

```mermaid
graph TD
    A[Input] --> B[LLM Call 1]
    A --> C[LLM Call 2]
    A --> D[LLM Call 3]
    B --> E[Aggregator]
    C --> E
    D --> E
    E --> F[Output]
```

### vs. Routing
| | Routing | Parallelization |
|---|---|---|
| Branches used | **One** | **All** |
| Aggregation | No (terminal paths) | Yes (results combined) |
| Latency | Sequential | Reduced |

### Who decides parallel tasks?
- In Level 2: **pre-decided by the developer** (not the agent)
- The developer knows from the business problem which tasks are independent

---

## 11. Pattern 4: Orchestrator–Worker

**When to use**: More autonomy needed than simple routing; task decomposition is dynamic.

```mermaid
graph TD
    A[User Query] --> B[Orchestrator LLM<br/>Decomposes Task]
    B --> C[Worker 1]
    B --> D[Worker 2]
    B --> E[Worker 3]
    C --> F[Synthesizer<br/>Combines + Reasons]
    D --> F
    E --> F
    F --> G[Output]
```

### Routing vs. Orchestrator–Worker

| Dimension | Routing | Orchestrator–Worker |
|---|---|---|
| **Handler list** | Fixed at build time | Can be dynamic |
| **Decision maker** | Simple classifier/LLM | Reasoning LLM call |
| **After dispatch** | Terminal paths (no synthesis) | Synthesizer combines results |
| **Plan changes** | No | Yes, based on intermediate results |
| **Cost** | Lower | Higher (more tokens for reasoning) |
| **Coordination complexity** | Low (1 input → 1 handler) | High (goal decomposition, synthesis) |

### Aggregator vs. Synthesizer
- **Aggregator**: Simply combines outputs → less agency, cheaper
- **Synthesizer**: Reasons about how pieces connect → more agency, more expensive
- Analogy: YouTube compilations (aggregation) vs. this lecture (synthesis — connecting patterns into a framework)

---

## 12. Pattern 5: Evaluator–Optimizer

**When to use**: Output quality must meet a standard; iterative refinement is needed.

```mermaid
graph TD
    A[Input] --> B[Generator LLM<br/>Produces Solution]
    B --> C[Evaluator<br/>Scores Against Rubric]
    C -->|Score < Threshold| D[Structured Feedback]
    D --> B
    C -->|Score ≥ Threshold| E[Accepted Output]
```

### Evaluator Options (increasing cost)

| Type | Speed | Cost | Best For |
|---|---|---|---|
| **Rule-based** (test runner, schema validator) | Fast | No LLM cost | Fixed format checks |
| **LLM-as-judge** with rubric | Moderate | LLM cost | Open-ended quality |
| **Human-in-the-loop** | Slow | Highest | High-stakes, low-volume |

### Design Guidelines
- Evaluator prompt matters **as much as** generator prompt
- Vague rubrics → useless feedback → no improvement
- Feedback must be **actionable** (not just a score)
- **Stop criteria**: threshold score, max rounds, or human approval

> *"This pattern is close to Level 3 but the workflow is still fixed — there's always a generator, an evaluator, and a fixed threshold."*

---

## 13. Level 3: Autonomous Agents

Designed for **open-ended goals** where control flow is **not pre-specified**.

### Characteristics
- Agent must: **plan → act → observe → replan** dynamically
- Appropriate for: long-horizon tasks, ambiguous requirements, dynamic discovery
- Tools: web search, code execution, file I/O, APIs, sub-agents
- Requirements: robust error handling, state awareness, human oversight checkpoints

### Frameworks
| Framework | Description |
|---|---|
| **LangGraph** | Graph-based agent orchestration |
| **AutoGPT** | Early autonomous agent system |
| **Claude Agents API** | Anthropic's SDK for autonomous agents |
| **OpenAI SDK** | OpenAI's agent development kit |

---

## 14. Coding Agent Architecture (Cloud Code)

[**PLACEHOLDER: Professor's slide showing coding agent architecture diagram**]

High-level flow of a coding agent:
1. **Human** provides query to the **interface** (harness: terminal, VS Code Agent View)
2. Harness has **autonomous agency** to pursue the goal
3. Uses a **language model** for reasoning
4. Operates in an **environment** (file system, terminal, web)
5. The agent loop: plan → execute tool → observe result → replan

> *"This interface — Cloud Code, Cursor, VS Code Agent View — is the harness. It has a language model and some environment for it to operate in."*

---

## 15. Key Questions from Class

1. **Q: Won't models eventually handle all these patterns automatically?**
   A: Yes — as models become more capable, some patterns will disappear. These patterns exist because of current model limitations (as of May 2026).

2. **Q: Are these patterns mutually exclusive?**
   A: No! They are building blocks. A router can lead to a chaining pattern on one branch and a parallelization pattern on another.

3. **Q: Who decides which tasks execute in parallel?**
   A: In Level 2 (workflows), the **developer pre-decides**. In Level 3, the agent decides.

4. **Q: Can a single model act as multiple specialists?**
   A: Yes — use the same model with different system prompts as experts in different areas.

5. **Q: Is there any training happening in these agentic workflows?**
   A: No. Pre-training and post-training are complete. We're using pre-trained models (Claude Sonnet 4, Opus 4) to build an **application layer**. No parameter updates.

6. **Q: What's the difference between aggregator and synthesizer?**
   A: Aggregator = simple combination of outputs (less agency). Synthesizer = reasons about connections between outputs (more agency, more expensive). Like YouTube compilation vs. a synthesized lecture.

---

## 16. Lecture Rating

### Rating: 9/10

**Strengths:**
- Exceptional conceptual clarity — the spectrum of agency framework is immediately actionable
- Three-level hierarchy (Augmented LLM → Workflows → Autonomous) is a powerful mental model
- Practical emphasis: "Start at Level 1, don't skip steps" — prevents over-engineering
- Five workflow patterns explained with real-world examples (credit card fraud, sales analytics)
- Honest about the field's pace: "I missed 20 days and was behind"
- Subway sandwich analogy for pattern composition was memorable
- Aggregator vs. synthesizer distinction with reflection assignment example was brilliant

**Areas for improvement:**
- Content-heavy session — some students struggled to follow all patterns in one sitting
- Multi-agent patterns (mentioned as Level 3) were deferred to next lecture

---

## Summary of Key Takeaways

1. **Agentic AI** = LLM controlling a loop of perception → reasoning → action → observation
2. **Spectrum of agency**: Augmented LLM → Workflows → Autonomous Agents
3. **Start simple** — most problems (70-80%) need only chaining, routing, or parallelization
4. **Tool calling** = where agency begins; the LLM decides which tools to invoke
5. **System prompt** is a sunk cost — use specialist agents rather than one bloated agent
6. **Five workflow patterns**: Prompt Chaining, Routing, Parallelization, Orchestrator–Worker, Evaluator–Optimizer
7. **Patterns are Lego blocks** — not mutually exclusive, mix and match freely
8. **Autonomous agents** (Level 3) = for open-ended goals, long-horizon tasks; most expensive
9. **No training** happens in agentic applications — we're building an application layer on pre-trained models
10. **Guardrails** (gates) can be inserted at any point in any workflow pattern
