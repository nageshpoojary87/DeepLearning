# DA225o Deep Learning — Lecture 10: MCP, A2A & Agentic Implementation
## Thursday, June 4, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Recap: Agentic Systems (3 Levels)](#1-recap-agentic-systems-3-levels)
2. [The Interoperability Problem](#2-the-interoperability-problem)
3. [MCP — Model Context Protocol (Deep Dive)](#3-mcp--model-context-protocol-deep-dive)
4. [MCP Architecture: Host, Client, Server](#4-mcp-architecture-host-client-server)
5. [MCP Invocation Flow](#5-mcp-invocation-flow)
6. [A2A — Agent-to-Agent Protocol](#6-a2a--agent-to-agent-protocol)
7. [MCP vs A2A Comparison](#7-mcp-vs-a2a-comparison)
8. [Hands-On: Building a Barista Agent (Anthropic SDK)](#8-hands-on-building-a-barista-agent-anthropic-sdk)
9. [The Agent Loop — Core of Every AI Agent](#9-the-agent-loop--core-of-every-ai-agent)
10. [Drink Name Resolution Bug — 3 Approaches](#10-drink-name-resolution-bug--3-approaches)
11. [MCP Server Implementation](#11-mcp-server-implementation)
12. [LangGraph: Graph-Based Agent Orchestration](#12-langgraph-graph-based-agent-orchestration)
13. [Production Patterns (Block 4)](#13-production-patterns-block-4)
14. [RAG vs Agents — Two Context Engineering Patterns](#14-rag-vs-agents--two-context-engineering-patterns)
15. [SDD Anti-Patterns & Best Practices](#15-sdd-anti-patterns--best-practices)
16. [Key Questions from Class](#16-key-questions-from-class)
17. [Lecture Rating](#17-lecture-rating)

---

## 1. Recap: Agentic Systems (3 Levels)

| Level | Name | Key Property |
|---|---|---|
| **1** | Augmented LLM | LLM + tools + memory; single prompt response |
| **2** | Workflow Patterns | Fixed, predetermined workflow; multiple augmented LLM calls |
| **3** | Autonomous Agent | Open-ended goals; perceive → plan → act → observe → replan |

> *"Planning and reasoning go hand in hand, and language model as a reasoning entity in the agent is what makes modern agentic AI frameworks very powerful."*

---

## 2. The Interoperability Problem

### Without Standards: N × M Integrations

```mermaid
graph LR
    A1[Agent 1] --> T1[Tool 1]
    A1 --> T2[Tool 2]
    A1 --> T3[Tool 3]
    A1 --> T4[Tool 4]
    A2[Agent 2] --> T1
    A2 --> T2
    A2 --> T3
    A2 --> T4
```

- 2 agents × 4 tools = **8 custom integrations**
- 10 agents × 100 tools = **1,000 integrations**
- Each agent must contain code for reading/understanding every tool
- Tool providers must write boilerplate for every agentic harness

### With Standards: N + M Integrations

```mermaid
graph LR
    A1[Agent 1] --> P[Standard Protocol]
    A2[Agent 2] --> P
    P --> T1[Tool 1]
    P --> T2[Tool 2]
    P --> T3[Tool 3]
    P --> T4[Tool 4]
```

- 2 agents + 4 tools = **6 integrations** (each connects to the standard once)
- Dramatically more scalable and maintainable

### The USB-C Analogy
> *"USB-C became the de facto standard for all connections. Similarly, MCP is becoming the USB-C port of AI — one universal interface for agent-tool communication."*

---

## 3. MCP — Model Context Protocol (Deep Dive)

**MCP** is an open standard introduced by **Anthropic** that defines how AI agents connect to external data sources and tools.

### Key Properties
- **Open source** — Anthropic deliberately made it an industry-wide standard
- **Separation of concerns**: capability providers (servers) vs. capability consumers (clients)
- Uses **JSON-RPC 2.0** as the message format
- **Stateless design** — any client can connect to any compliant server

### What MCP Solves
| Without MCP | With MCP |
|---|---|
| Tools coded directly into app | Tools served via standard protocol |
| LLM change → all integrations rewritten | LLM change → zero tool changes |
| Tool provider writes N integrations | Tool provider writes 1 MCP server |
| No tool reuse across agents | Any agent can use any MCP server |

### Three Primitives Exposed by MCP

| Primitive | Description | Example |
|---|---|---|
| **Tools** | Functions the LLM can call | search, compute, place_order |
| **Resources** | Data the LLM can read | files, database rows, API responses |
| **Prompts** | Reusable prompt templates from the tool provider | Optimized prompts for specific tools |

> *"The tool developer knows what kind of prompts work well with their tools. MCP servers can expose these prompt templates so clients use them correctly."*

---

## 4. MCP Architecture: Host, Client, Server

```mermaid
graph TD
    subgraph Host["Host (Your Application)"]
        LLM[Language Model]
        Client[MCP Client]
    end
    
    Client <-->|JSON-RPC 2.0| S1[MCP Server 1<br/>Weather API]
    Client <-->|JSON-RPC 2.0| S2[MCP Server 2<br/>Database]
    Client <-->|JSON-RPC 2.0| S3[MCP Server 3<br/>File System]
    
    LLM <--> Client
```

| Component | Role | Examples |
|---|---|---|
| **Host** | Application that embeds the LLM; manages user interaction and agent lifecycle | Anthropic SDK app, LangGraph app, VS Code Agent |
| **Client** | Lives inside the host; speaks MCP protocol; manages connections to servers | One client can connect to **multiple** servers |
| **Server** | External process exposing tools/resources/prompts | Database server, web search, file system |

### Transport Layers

| Transport | Use Case | Where |
|---|---|---|
| **STDIO** (Standard I/O) | Learning/development; client and server on same machine | Local development |
| **HTTP Streaming** | Production; server on the internet | Real-world applications |

> *"For learning, we use STDIO where client and server sit on the same computer. In production, MCP server sits somewhere on the internet and communicates via HTTP streaming."*

---

## 5. MCP Invocation Flow

```mermaid
sequenceDiagram
    participant User
    participant Host as Host (Harness)
    participant Client as MCP Client
    participant LLM
    participant Server as MCP Server

    User->>Host: "What's the weather in Bangalore?"
    Host->>Client: Get available tools
    Client->>Server: list_tools()
    Server-->>Client: [get_temperature, get_rain]
    Client-->>Host: Tool descriptions
    Host->>LLM: System prompt + user query + tool list
    LLM-->>Host: "call get_temperature(city='Bangalore')"
    Host->>Client: Execute tool call
    Client->>Server: call_tool("get_temperature", {city: "Bangalore"})
    Server-->>Client: Result: 28°C
    Client-->>Host: Tool result
    Host->>LLM: Original context + tool result
    LLM-->>Host: "The temperature in Bangalore is 28°C"
    Host-->>User: Final response
```

### Key Insight: Runtime Tool Discovery
- Without MCP: tool list is **hard-coded** at build time
- With MCP: tools are discovered at **runtime** via `session.list_tools()`
- When server adds a new tool, client picks it up **automatically** — no code change needed

---

## 6. A2A — Agent-to-Agent Protocol

**A2A** is a protocol created by **Google** and handed to the **Linux Foundation** as an open standard for agent-to-agent communication.

### Why A2A is Needed
- MCP solves agent ↔ tool communication
- But what about agents built on **different frameworks** needing to talk to each other?
  - Agent on Vertex AI (Gemini) ↔ Agent on Claude (Anthropic)
  - MCP alone cannot solve this

[**PLACEHOLDER: Professor's diagram showing Vertex AI agents with Gemini ADK + MCP on one side, Claude agents with Anthropic ADK + MCP on the other, connected via A2A**]

### Three Layers of A2A

| Layer | Name | Purpose |
|---|---|---|
| **1** | Canonical Data Model | Core data structures (task, message, agent card, artifact); protocol-agnostic; expressed as protocol buffer messages |
| **2** | Abstract Operations | Fundamental capabilities: send_message, stream_message, get_task, list_tasks, cancel_task, get_agent_card |
| **3** | Protocol Binding | Transport-specific: JSON-RPC, gRPC, HTTP REST endpoints, custom bindings |

### The Vision
> *"Build with any ADK (SDK), equip with MCP, talk to each other using A2A."*

### Current Status (June 2026)
- MCP: **widely adopted**, production-ready
- A2A: **still developing**, limited real-world usage
- A2A may struggle to gain traction because agents can be exposed as MCP tools (blurring the distinction)

---

## 7. MCP vs A2A Comparison

| Dimension | MCP | A2A |
|---|---|---|
| **Scope** | Agent ↔ Tool | Agent ↔ Agent |
| **Created by** | Anthropic | Google |
| **Governed by** | Open standard | Linux Foundation |
| **Discovery** | Tool list in context | Agent card |
| **Output** | Tool result | Task artifact |
| **Adoption** | Widely used | Still developing |
| **Can they coexist?** | Yes — complementary protocols |

> *"If you consider an agent as a tool sitting on a server, then MCP is enough. Maybe that's why A2A isn't picking up as well."*

---

## 8. Hands-On: Building a Barista Agent (Anthropic SDK)

### Tutorial Structure (4 Blocks + upcoming 5th)

| Block | Topic | Complexity |
|---|---|---|
| **1** | Agent concepts, tools, agent loop, state, MCP | Foundational |
| **2** | Single agent barista (bare-bones SDK, no framework) | Core |
| **3** | LangGraph implementation (multi-agent, graph-based) | Intermediate |
| **4** | Production patterns (memory, dynamic tools, fan-out) | Advanced |
| **5** | Agent evaluations (upcoming) | Advanced |

### Block 2: Anthropic SDK — Bare Bones Implementation

Three components every agent needs:
1. **Tool definitions** (what the LLM sees — schema)
2. **Tool implementations** (what actually runs — business logic)
3. **The agent loop** (while loop orchestrating LLM ↔ tool calls)

### Tool Definition Example (Without MCP)
```python
tools = [{
    "name": "get_menu",
    "description": "Returns available drinks optionally filtered by category",
    "input_schema": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": ["hot", "cold", "all"],
                "description": "Filter drinks by category"
            }
        }
    }
}]
```

### System Prompt
```
You are a friendly barista assistant.
Help customers browse the menu, check availability, and place orders.
Always check inventory before placing an order.
```

---

## 9. The Agent Loop — Core of Every AI Agent

> *"Every agent, no matter how complex the framework, always runs a while loop."*

```mermaid
flowchart TD
    A[Start: User Message] --> B{While True}
    B --> C[Call LLM with context + tools]
    C --> D{Stop Reason?}
    D -->|end_turn| E[Return Final Answer]
    D -->|tool_use| F[Run Tool, Get Result]
    F --> G[Append tool call + result to messages]
    G --> B
    D -->|max_tokens| H[Handle truncation]
```

### Three Stop Reasons from LLM

| Stop Reason | Meaning | Action |
|---|---|---|
| **end_turn** | LLM has the final answer | Exit loop, return response |
| **tool_use** | LLM wants to call a tool | Run tool, append result, loop again |
| **max_tokens** | Token limit hit | Handle gracefully (error or continue) |

### Key Properties
- **Stateless**: entire conversation history sent with **every** LLM call
- Single LLM turn can request **multiple tools** (parallel tool calls)
- The LLM **never executes code** — it only generates "I want to call this tool with these arguments"
- The **harness** executes the tool and injects results back into context

---

## 10. Drink Name Resolution Bug — 3 Approaches

### The Bug
User asks for "ice latte" → tool checks inventory for "ice latte" → returns NOT AVAILABLE.
But inventory has "Iced Latte" (capital I, capital L) → **case mismatch!**

### Three Solutions

| Approach | Method | Pros | Cons |
|---|---|---|---|
| **1. Canonical Match** | `drink.lower() == query.lower()` | Fast, zero dependencies | Fails on typos ("latee", "laatte") |
| **2. Fuzzy Match** | RapidFuzz library for approximate matching | Handles typos & near-matches | External dependency |
| **3. Prompt Engineering** | Add to system prompt: "Always call get_menu first and use the drink name exactly as it appears in the menu" | No code changes, modern approach | Relies on model capability |

> *"Approach 3 offloads the ambiguity resolution to the LLM itself. The model resolves spelling mistakes before calling check_inventory."*

---

## 11. MCP Server Implementation

### Without MCP (Manual)
- Write tool schema by hand (name, description, input_schema)
- Write `dispatch_tool()` with if-else routing
- Return results as `json.dumps()`

### With MCP (FastMCP)
- Use `@mcp.tool` decorator on Python functions
- Schema **auto-generated** from function signature and type hints
- Description **auto-generated** from docstring
- Routing handled automatically by FastMCP
- Serialization handled automatically

### What `@mcp.tool` Does (3 Things)
1. **Registers** the function as a tool the client can discover via `list_tools()`
2. **Generates input schema** automatically from function type hints
3. **Generates tool description** from the function's docstring

### MCP Inspector
- Use `npx @modelcontextprotocol/inspector` to visualize what an MCP server contains
- Useful for debugging and verifying tool registrations

> *"MCP only changes the transport and schema generation, not what tools you actually call. The business logic stays identical."*

---

## 12. LangGraph: Graph-Based Agent Orchestration

### Why Use a Framework?
- Block 2's manual loop works for **single agent**
- Multiple agents, memory management, authentication → complexity grows
- LangGraph makes orchestration **explicit and visual**

### Core Concepts

| Concept | Description |
|---|---|
| **Shared State** | Every node receives full state, returns partial update; LangGraph merges |
| **Nodes** | Python functions that take state, return dictionary updates |
| **Edges** | Linear (A→B) or Conditional (if valid → B, else → end) |
| **Graph** | The assembled workflow that LangGraph executes |

### Barista Multi-Agent Pipeline (Prompt Chaining)

```mermaid
graph LR
    S[Start] --> OA[Order Agent]
    OA -->|Valid| IA[Inventory Agent]
    OA -->|Invalid| E[End]
    IA -->|In Stock| BA[Billing Agent]
    IA -->|Out of Stock| E
    BA --> E
```

### Key Pattern
- Agents communicate **via state** — no direct calls between agents
- Agent writes to state (e.g., drink_name) and returns
- LangGraph decides what runs next based on conditional edges

### Professor's Opinion on LangGraph
> *"Many developers don't like LangGraph — they believe SDK is sufficient and gives more control. I also believe that. You don't really need LangGraph per se. But LangGraph makes orchestration explicit and visual."*

---

## 13. Production Patterns (Block 4)

| Pattern | Description |
|---|---|
| **Memory / Preferences** | Maintain user history, personalized greetings, preference learning across sessions |
| **Dynamic Tools** | Pricing based on demand, queue length, or customer profile (dynamic billing agent) |
| **Fan-Out (Parallelization)** | Inventory agent + Nutrition agent run **simultaneously** → merge → billing agent |

### Fan-Out Example

```mermaid
graph TD
    OA[Order Agent] --> IA[Inventory Agent]
    OA --> NA[Nutrition Agent]
    IA --> M[Merge]
    NA --> M
    M --> BA[Billing Agent]
```

> *"When you order something, together with the bill, the nutrition component also comes back. These are independent tasks that can run in parallel."*

---

## 14. RAG vs Agents — Two Context Engineering Patterns

Both are patterns for **context engineering** — providing the right context and instructions to an LLM.

| Dimension | RAG | Agents |
|---|---|---|
| **Origin pattern** | Retrieve → Generate | Perceive → Plan → Act → Verify |
| **Context source** | Augmented by database retrieval | Gathered by interacting with environment |
| **Control flow** | Usually fixed (query → retrieve → generate) | Dynamic (plan → act → observe → replan) |
| **Complexity** | Lower | Higher |

### RAG Progression
- **Naive RAG**: often fails (discussed in previous lectures)
- **Hybrid RAG**: combines sparse + dense retrieval
- **Agentic RAG**: state-of-the-art; agent decides what to retrieve, can do multi-hop reasoning

> *"Both are for context engineering. The better we write the prompt and context, the lesser token usage and agentic overhead."*

---

## 15. SDD Anti-Patterns & Best Practices

### Anti-Pattern: "Vibe Coding" Then Retroactively Updating Spec

The professor reviewed a student's GitHub commit history and identified problematic patterns:

| Pattern | Quality | Issue |
|---|---|---|
| Vague prompts: "Can you re-look at the training?" | Poor | Open-ended, wastes tokens |
| "Add it to spec" after code is written | Poor | Defeats purpose of SDD |
| "Update specs to put prompt always as..." | Acceptable | At least directing spec updates |
| Writing spec first, then implementing | **Best** | True SDD workflow |

> *"Try to avoid the pattern of vibing and then updating spec just to satisfy the course requirement. It doesn't help you."*

### Prompt Engineering → Context Engineering → Harness Engineering

| Era | Focus | Status (2026) |
|---|---|---|
| **Prompt Engineering** | Craft perfect prompts for weak models | **Dead** — models handle ambiguity |
| **Context Engineering** | Provide right information + instructions | Active |
| **Harness Engineering** | Design the scaffold around the LLM | Current frontier |

> *"Prompt engineering as a field does not exist anymore. It is only context engineering and harness engineering."*

---

## 16. Key Questions from Class

1. **Q: Does the LLM load all function schemas into its context?**
   A: Yes. When the call goes, all function schemas from MCP get loaded into context.

2. **Q: If I add a new tool, will the LLM use it just from description and schema?**
   A: Depends on model capability. Claude is very good at tool calling (Anthropic specifically trained for it). Gemini models may not be as good. This is a property of the model itself.

3. **Q: Won't repeated tool calls blow the context and get stuck in a loop?**
   A: Capable models know they've already called a tool and won't repeat. Less capable models might loop. You should also implement max-iteration guards in your harness.

4. **Q: Won't too many tool descriptions exceed the token limit?**
   A: Tool developers should write succinct descriptions. Dynamic tool broadcasting can expose only relevant tools for the current problem.

5. **Q: Who governs security and privacy for tool access?**
   A: Application-level guardrails. When tool calls come in, they must be sanitized for PII, prompt injection attacks, etc. Gates sit inside the harness.

6. **Q: Can we use MCP for A2A if agents are exposed as MCP servers?**
   A: Yes — if agents can be defined as tools, MCP is sufficient. This may be why A2A isn't gaining traction as quickly.

7. **Q: Is it better to use smaller locally-hosted models for API calls?**
   A: Depends on constraints and total cost. Thorough testing and evaluation is necessary.

---

## 17. Lecture Rating

### Rating: 8/10

**Strengths:**
- Excellent structural progression: recap → interoperability problem → MCP deep dive → hands-on code → production patterns
- USB-C analogy makes MCP instantly intuitive
- N×M vs N+M integration argument is compelling and memorable
- Live code walkthrough of the agent loop makes abstract concepts concrete
- Case mismatch debugging exercise (3 approaches) teaches practical agent debugging
- Honest assessment: "Prompt engineering as a field does not exist anymore"
- Direct feedback on student assignment anti-patterns (vibe coding → spec) was valuable

**Areas for improvement:**
- Rushed through Blocks 3 and 4 due to time constraints — students asked to self-study
- A2A protocol covered superficially (but fairly — it's still nascent)
- Screen sharing issues during MCP Inspector demo

---

## Summary of Key Takeaways

1. **Interoperability** is the core challenge: N×M integrations without standards → N+M with MCP
2. **MCP** = USB-C for AI: universal interface between agents and tools (Anthropic, open standard)
3. **MCP Architecture**: Host (app) → Client (protocol layer) → Server (tool provider)
4. **Three MCP primitives**: Tools (functions), Resources (data), Prompts (templates)
5. **A2A** = agent-to-agent communication (Google → Linux Foundation); still developing
6. **The Agent Loop**: `while not done → call LLM → if tool_use: run tool, append result → repeat`
7. **Every agent** = tool definitions + tool implementations + the loop
8. **MCP `@mcp.tool`** decorator auto-generates schema from function signatures and docstrings
9. **LangGraph** makes orchestration explicit but SDK alone is sufficient for most cases
10. **RAG** = retrieve-then-generate; **Agents** = perceive-plan-act-verify; both are context engineering
11. **Prompt engineering is dead** → context engineering + harness engineering is the frontier
12. **SDD anti-pattern**: Don't "vibe code" then retroactively update specs
