# DA 225o Deep Learning (Summer 2026) — Lecture 1 Notes

**Course:** DA 225o Deep Learning  
**Session:** Saturday Sessions, Summer 2026  
**Institution:** Indian Institute of Science (IISc), Bangalore  
**Department:** Computational and Data Sciences (CDS)  
**Instructor:** Prof. Deepak Subramani (PCC Convener — Data Science & Business Analytics program)  
**Lecture Duration:** ~2 hours 36 minutes  

> **Note:** Despite the course title "Deep Learning," this course focuses on **Generative AI, NLP, Agentic AI, LLM Engineering, Transformer Architecture, Context Engineering, and LLM Evals/Ops.**

---

## Table of Contents

1. [Course Logistics](#1-course-logistics)
2. [AI Snake Oil — The Hype Problem](#2-ai-snake-oil--the-hype-problem)
3. [What is AI?](#3-what-is-ai)
4. [Narrow AI vs AGI](#4-narrow-ai-vs-agi)
5. [Three Questions to Determine if Something is AI](#5-three-questions-to-determine-if-something-is-ai)
6. [The Input/Output Space Framework](#6-the-inputoutput-space-framework)
7. [Interactive Poll — Analyzing 4 Real-World Scenarios](#7-interactive-poll--analyzing-4-real-world-scenarios)
8. [Natural Language vs Computer Language](#8-natural-language-vs-computer-language)
9. [Cost-Benefit Thinking for AI](#9-cost-benefit-thinking-for-ai)
10. [GenAI Use Cases](#10-genai-use-cases)
11. [Conversational Commerce — A Major Opportunity](#11-conversational-commerce--a-major-opportunity)
12. [Automated Barista App — Detailed Demo](#12-automated-barista-app--detailed-demo)
13. [Predictive AI vs Generative AI](#13-predictive-ai-vs-generative-ai)
14. [ML vs Deep Learning — Historical Evolution](#14-ml-vs-deep-learning--historical-evolution)
15. [Agentic AI Systems — Architecture & Design](#15-agentic-ai-systems--architecture--design)
16. [Customer Support GenAI Solution — End-to-End Workflow](#16-customer-support-genai-solution--end-to-end-workflow)
17. [Specification-Driven Development](#17-specification-driven-development)
18. [Key Takeaways & Lecture Rating](#18-key-takeaways--lecture-rating)

---

## 1. Course Logistics

| Item | Details |
|------|---------|
| **Schedule** | Saturdays, 9:00 AM – 12:15 PM; additional weekday session TBD |
| **Tool** | Claude Code (Cloud Pro subscription recommended, ~$20/month) |
| **AI Tutor** | An experimental AI tutor will be used during the course |
| **Grading (Indicative)** | ~5% / 30% / 65% split |
| **Project** | Build an agentic AI system (45+ example projects listed in syllabus) |

### Weekly Schedule Overview

| Weeks | Topics |
|-------|--------|
| 1–2 | Problem solving approach; when to use GenAI |
| 3–4 | Transformer architecture deep dive (tokenization → decoding) |
| 5–6 | KV caches, agent workflows, SDK, context engineering |
| 7–8 | Spec-driven development |
| 9–10 | Project proposals, LLM evals (axial/open coding), LLM Ops, security, HCI |
| Final | Dissertation guidance, exam |

---

## 2. AI Snake Oil — The Hype Problem

> AI has become a **buzzword**. Every company slaps "AI" on their product.

**Two critical questions to ask:**
1. **Is the solution actually using AI?** (or is it rule-based/fixed-menu disguised as AI?)
2. **Does it actually work?** (or is it just marketing?)

**Key Insight:** Healthy skepticism is necessary. Verify claims before accepting that something is genuinely AI-powered.

---

## 3. What is AI?

**Formal Definition:**
> *"The ability of a digital computer or computer-controlled robot to perform tasks commonly associated with intelligent beings."*

**Breaking it down:**
- **Natural Intelligence** = the ability to *acquire* and *apply* knowledge and skills
- **Artificial Intelligence** = giving this same ability to computers

The emphasis is on two verbs: **acquire** (learn) and **apply** (use in context).

---

## 4. Narrow AI vs AGI

| Aspect | Narrow AI | AGI |
|--------|-----------|-----|
| **Scope** | Specific task only | General human-like intelligence |
| **Example** | X-ray fracture detection | The "Chitti Robot" from the movie *Enthiran* |
| **Status** | Deployed everywhere today | Philosophical debate; some argue Claude Opus may qualify by generous definitions |

**Key Point:** Most deployed AI systems today are **narrow AI** — excellent at one specific task but unable to generalize.

---

## 5. Three Questions to Determine if Something is AI

### Q1: Does the task require significant effort/training for a human to perform?

- **Example:** An orthopedic surgeon reading X-rays — requires ~15 years of training
- If a task requires extensive human training, automating it likely involves AI
- If any untrained person can do it (e.g., pressing a button), it probably doesn't need AI

### Q2: Was the system behavior directly specified in code, or did it indirectly emerge from learning/searching?

| Approach | Example | Is it AI? |
|----------|---------|-----------|
| **Rule-based** | COVID triage: "If SpO2 < 90 → admit to ICU" | No — directly coded |
| **Learned** | System discovers the threshold from data | Yes — behavior emerged from learning |

### Q3: Can the system make autonomous decisions with flexibility?

- **Example:** Self-driving car — takes visual input and autonomously decides steering angle, brake pressure, and acceleration
- The system makes flexible decisions in novel situations, not just following a script

```
┌─────────────────────────────────────────────────────┐
│        THE THREE-QUESTION AI LITMUS TEST            │
│                                                     │
│  Q1: Does a human need training to do this task?    │
│         │ YES                        │ NO           │
│         ▼                            ▼              │
│  Q2: Does behavior emerge from      Probably        │
│      learning (not hard-coded)?     not AI          │
│         │ YES           │ NO                        │
│         ▼               ▼                           │
│  Q3: Autonomous      Rule-based                     │
│      decisions?      system                         │
│         │ YES                                       │
│         ▼                                           │
│      ✅ This is AI                                  │
└─────────────────────────────────────────────────────┘
```

---

## 6. The Input/Output Space Framework

> **This is the single most important framework from Lecture 1.**

The key insight for determining where AI fits in a solution:

| Input Space | Output Space | AI Needed? | Example |
|-------------|-------------|------------|---------|
| **Wide** (natural language, images) | **Wide** | Yes | Live translation system |
| **Wide** | **Narrow** | Likely yes | Voice command → fixed action |
| **Narrow** (fixed menus, radio buttons) | **Narrow** | No | Online pizza order form |
| **Narrow** | **Wide** | Depends | Template-based report generation |

**Wide input/output space** = the space of all possible inputs/outputs is vast and unstructured (e.g., any sentence in English, any photograph).

**Narrow input/output space** = fixed, constrained, enumerable (e.g., dropdown menus, radio buttons, temperature readings).

> **Rule of Thumb:** When the input or output space involves natural language or unstructured data, AI is almost certainly needed.

---

## 7. Interactive Poll — Analyzing 4 Real-World Scenarios

### Scenario 1: Hospital OPD Reception System
- **Question:** Is it AI?
- **Answer:** **NOT necessarily AI** if the interface is a keyboard/form entry.
- **Key Insight:** AI is needed only at the **CHI (Computer-Human Interface) layer** — if you add a camera or voice interface, that layer needs AI. The backend (patient registration, appointment scheduling) can be entirely rule-based.
- **Lesson:** AI placement matters — it's often at the interface, not the core logic.

### Scenario 2: Live Translation of a Political Rally
- **Answer:** **YES, this is AI** — wide input space (any speech in Language A) and wide output space (real-time speech in Language B). Speech-to-speech translation requires understanding, generation, and flexibility.

### Scenario 3: Ordering Pizza at Domino's
- **Answer:** **NOT necessarily AI** — the existing system uses fixed menus, radio buttons, and a narrow input/output space. However, if you add a **natural language chat interface** ("I want a large pepperoni with extra cheese"), then AI is needed.

### Scenario 4: Temperature Control in an AC
- **Answer:** **NOT AI** — this is classical control theory (thermostat/PID controller). However, if the AC had cameras, occupancy sensors, and made autonomous decisions about comfort optimization per person, it *could* become AI.

---

## 8. Natural Language vs Computer Language

| Property | Natural Language | Computer Language |
|----------|-----------------|-------------------|
| **Origin** | Usage comes first, rules are derived later | Rules are defined first, usage follows |
| **Examples** | English, Tamil, Hindi | C, Fortran, Python |
| **Ambiguity** | Highly ambiguous, context-dependent | Precise, unambiguous |

> **Key Rule:** Whenever natural language is an input or output, AI is almost certainly needed to process it.

---

## 9. Cost-Benefit Thinking for AI

> **Every AI call = API call = money.**

**Default mindset should be:** *"Can I solve this WITHOUT an API call first?"*

- AI should be used when it provides genuine value, not just because it's trendy
- If a rule-based or classical approach works, prefer it (cheaper, faster, more predictable)
- **BUT:** If the business demands AI (e.g., conversational interface for competitive advantage), provide it — while knowing the alternatives

**Business Reality:** Sometimes the customer wants AI even when a simpler solution exists. Know both approaches so you can make informed tradeoffs.

---

## 10. GenAI Use Cases

Prof. Subramani listed the following major categories:

1. **Personal Assistant** — scheduling, email drafting, task management
2. **Content Creation** — articles, marketing copy, social media posts
3. **Legal & Compliance** — contract review, regulation analysis
4. **Interactive Entertainment** — games, storytelling, NPC dialogue
5. **Customer & Marketing Insights** — sentiment analysis, trend detection
6. **Social Media Management** — content scheduling, response generation
7. **HR Management** — resume screening, interview scheduling

---

## 11. Conversational Commerce — A Major Opportunity

### What is Conversational Commerce?
Purchasing goods and services through **messaging-based conversations** rather than traditional menu-based e-commerce (radio buttons, dropdowns, cart pages).

### Key Statistics & Insights
- **3–5X higher conversion rates** compared to traditional e-commerce
- Major platforms: WhatsApp Business, Instagram Shopping
- **Meta's strategy:** Open-source their models + own the distribution channel (WhatsApp, Instagram, Facebook)

### The Kirana Store Opportunity
- India has millions of small kirana (grocery) stores
- Most are NOT digitized yet
- Conversational commerce via WhatsApp could digitize these stores affordably
- A customer sends a WhatsApp message: *"I need 2 kg rice, 1 kg dal"* → the bot processes the order, arranges delivery

```
┌──────────────┐     WhatsApp      ┌──────────────┐
│   Customer   │ ◄──────────────► │  AI Chatbot   │
│  (WhatsApp)  │    Conversation   │  (Backend)    │
└──────────────┘                   └──────┬───────┘
                                          │
                               ┌──────────┴──────────┐
                               │                     │
                         ┌─────▼─────┐        ┌──────▼──────┐
                         │ Inventory │        │  Payment    │
                         │  Database │        │  Gateway    │
                         └───────────┘        └─────────────┘
```

---

## 12. Automated Barista App — Detailed Demo

A conversational commerce demo showcasing an AI-powered coffee ordering bot.

### Demonstrated Capabilities:

| Capability | Example from Demo |
|-----------|-------------------|
| **Upselling** | "Belgian chocolate coffee is trending in your area!" |
| **Cross-selling** | "Would you like a masala cheese toast with that?" |
| **Personalization** | Remembers customer's preferred branch (HSR Layout Branch 7) |
| **Payment Integration** | Generates QR code for payment directly in chat |
| **Knowing When to Stop** | Stops upselling once the customer makes a taste/specification decision |

### Architecture Insights:
The barista bot is an **agentic AI system** that accesses at least **4 databases:**
1. **Customer database** — purchase history, preferred branch
2. **Staff database** — who is serving at which branch
3. **Trends database** — what's trending in the customer's region
4. **Menu database** — available items, prices, customizations

---

## 13. Predictive AI vs Generative AI

### The 2022 Landscape (Predictive AI)
Different models needed for each input-output pair:
- **Tabular data** → XGBoost, Random Forest
- **Images** → CNN (Convolutional Neural Networks)
- **Text** → BERT, RNNs
- Each problem required a separate, specialized model

### The 2026 Landscape (Generative AI)
- **One architecture** (Transformers) handles ALL modalities
- Text, images, audio, video, code — all processed by transformer-based generative models
- The paradigm has shifted from "many specialized models" to "one foundation model + fine-tuning/prompting"

```
    2022 (Predictive AI)              2026 (Generative AI)
    ┌─────────────────┐              ┌─────────────────────┐
    │ Tabular → XGBoost│             │                     │
    │ Image   → CNN    │    ──►      │   Transformer Model │
    │ Text    → BERT   │             │   (handles ALL)     │
    │ Audio   → RNN    │             │                     │
    └─────────────────┘              └─────────────────────┘
```

---

## 14. ML vs Deep Learning — Historical Evolution

> **Deep Learning IS Machine Learning** — specifically, ML with deep (multi-layer) neural network stacks.

### Timeline:
| Era | Technology | Key Characteristics |
|-----|-----------|---------------------|
| **Pre-2000** | SVMs, single-layer NNs | Limited depth, CPU-only |
| **2006+** | Multi-layer NNs | GPU-enabled training, "deep" networks coined |
| **2017+** | Transformers | Attention mechanism, scalable, dominant architecture |
| **2022+** | Foundation Models / LLMs | Pre-trained on massive data, generalize across tasks |

---

## 15. Agentic AI Systems — Architecture & Design

### Definition
> **Agentic AI** = A system that **independently pursues goals, makes decisions, and takes actions** in its domain of expertise.

### Three Core Properties:

| Property | Description | Barista Bot Example |
|----------|-------------|---------------------|
| **State Awareness** | Knows the current context and history | Knows what the user has ordered before, their preferred branch |
| **Reactive & Proactive Actions** | Reactive = respond to requests; Proactive = initiate actions | Reactive: "Take the purchase." Proactive: "Would you like Belgian chocolate?" |
| **Tool Access** | Can access external databases, APIs, knowledge bases | Queries menu DB, trends DB, customer history DB, staff DB |

### Architecture Components:

```
          ┌─────────────────────────────────┐
          │        HUMAN STAKEHOLDER        │
          │     (Customer / Operator)       │
          └───────────────┬─────────────────┘
                          │ conversation
                          ▼
          ┌─────────────────────────────────┐
          │          AI AGENT               │
          │  ┌───────────────────────────┐  │
          │  │  Goal Description         │  │
          │  │  Tool Descriptions (specs)│  │
          │  │  Reasoning (LLM)          │  │
          │  │  Action (via MCP/tools)   │  │
          │  └───────────────────────────┘  │
          └───────┬────────┬────────┬───────┘
                  │        │        │
         ┌────────▼──┐ ┌──▼──────┐ ┌▼─────────┐
         │ Sub-Agent │ │Sub-Agent│ │ Sub-Agent │
         │ Upselling │ │Cross-   │ │ Trend     │
         │           │ │Selling  │ │ Recommend │
         └─────┬─────┘ └────┬────┘ └─────┬─────┘
               │             │            │
          ┌────▼────┐  ┌─────▼───┐  ┌─────▼────┐
          │  Menu   │  │Customer │  │ Regional │
          │  DB     │  │History  │  │ Trends   │
          │         │  │  DB     │  │   DB     │
          └─────────┘  └─────────┘  └──────────┘
```

### Monolithic vs Multi-Agent Architecture

| Aspect | Monolithic (Single Agent) | Multi-Agent (Sub-Agents) |
|--------|--------------------------|-------------------------|
| **Response Time** | Slower | Faster (parallel execution) |
| **Time to First Token** | Higher | **Reduced** (sub-agents pre-compute) |
| **Maintainability** | Harder as complexity grows | Easier (separation of concerns) |
| **User Experience** | Acceptable | Better |

### Key Frameworks Mentioned:
- **Anthropic Agent Development Toolkit** (Claude-based)
- **OpenAI Agent SDK**
- **MCP (Model Context Protocol)** — standardizes how AI agents interact with tools, databases, and external systems

### Reasoning + Action Loop:
- **Reasoning** → performed by the **language model** (LLM)
- **Action** → performed through **tools and MCP-based integrations**
- Sub-agents run in **parallel**, feeding context back to the main agent for decision-making

---

## 16. Customer Support GenAI Solution — End-to-End Workflow

Prof. Subramani walked through designing a complete GenAI customer support system (for platforms like Swiggy, Zepto, Amazon).

### Current State (Most Companies)
Most e-commerce "chatbots" are actually **fixed-menu systems** disguised as conversational AI:
- "Which order do you have a problem with?" → Select from list
- "What is the problem?" → Items missing / Ordered wrong item / Items rotten → Select

### Proposed GenAI Solution — Full Workflow:

```
┌────────────┐
│  Customer  │──── "I received rotten apples" ────┐
│   Query    │                                     │
└────────────┘                                     ▼
                                          ┌─────────────────┐
                                          │ INTENT DETECTION │
                                          │ (Simple/Complex) │
                                          └────────┬────────┘
                                    ┌──────────────┼──────────────┐
                                    ▼              │              ▼
                            ┌──────────────┐       │     ┌────────────────┐
                            │ Simple Query │       │     │ Critical Issue │
                            │ "Where is    │       │     │ (Unknown type) │
                            │  my order?"  │       │     └───────┬────────┘
                            └──────┬───────┘       │             │
                                   │               │             ▼
                                   ▼               │    ┌────────────────┐
                            ┌──────────────┐       │    │ HUMAN AGENT    │
                            │ Direct Tool  │       │    │ (Escalation)   │
                            │ Call → GPS   │       │    └────────────────┘
                            │ Response     │       │
                            └──────────────┘       ▼
                                          ┌─────────────────┐
                                          │ AI-ASSISTED     │
                                          │ AGENT (Complex) │
                                          └────────┬────────┘
                                    ┌──────────────┼──────────────┐
                                    ▼              ▼              ▼
                            ┌──────────┐  ┌──────────────┐ ┌───────────┐
                            │ Order    │  │ Fraud        │ │ Image     │
                            │ Lookup   │  │ Detection    │ │ Verify    │
                            │ Sub-Agent│  │ Sub-Agent    │ │ Sub-Agent │
                            └──────────┘  └──────────────┘ └───────────┘
                                                │                │
                                                ▼                ▼
                                    ┌──────────────────┐  ┌─────────────┐
                                    │ Check return     │  │ CV model:   │
                                    │ history for fraud│  │ is apple    │
                                    │ patterns         │  │ actually    │
                                    └──────────────────┘  │ rotten?     │
                                                          └─────────────┘
                                          ┌─────────────────┐
                                          │ GENERATE        │
                                          │ RESPONSE        │
                                          └────────┬────────┘
                                                   ▼
                                          ┌─────────────────┐
                                          │ SATISFACTION    │
                                          │ CHECK           │
                                          └────────┬────────┘
                                         ┌─────────┼─────────┐
                                         ▼                    ▼
                                   ┌───────────┐      ┌──────────────┐
                                   │ Satisfied │      │ Not Satisfied│
                                   │ → CASE    │      │ → Escalate   │
                                   │   CLOSED  │      │   to Human   │
                                   └───────────┘      └──────────────┘
```

### Key Design Decisions Highlighted:
1. **Intent Detection** must classify query complexity early (reduces latency for simple queries)
2. **Fraud Detection Sub-Agent** — checks user's return/complaint history to decide whether to request photo evidence
3. **Computer Vision Sub-Agent** — a **simple ML model** (not necessarily a transformer) to verify uploaded images (e.g., is the apple actually rotten?)
4. **Human Fallback** — always available for critical or unresolvable issues
5. **Memory Buffers** — maintain conversation context across turns
6. **Feedback Collection** — post-resolution

> **Key Lesson:** As a solution architect, your job is to draw this end-to-end workflow diagram, identify every step, and keep it as **simple as possible**. Simpler solutions are easier to maintain, serve, and have fewer bugs.

---

## 17. Specification-Driven Development

### The Paradigm Shift

| Era | Human Skill | What AI Does |
|-----|-------------|--------------|
| **Pre-2024** | Writing code | Autocomplete, syntax checking |
| **2024–2026** | Writing **specifications** + **unit tests** | Writing ALL the code |

### Core Principles:

1. **Your USP is no longer coding** — coding can be outsourced to Claude Code / AI agents
2. **Your USP is now:**
   - Writing clear, detailed specifications
   - Defining correct unit tests and evaluation criteria
   - Anticipating edge cases and failure modes
   - Understanding business requirements deeply
   - Architecting solutions as modular microservices (not monolithic blocks)

3. **When code breaks:** Don't debug endlessly — scrap and regenerate from an updated specification. This reduces token usage (avoids AI going in fix-loops).

4. **Claude Code `/init`:** Initializes on a codebase, reads everything, and generates natural language descriptions of what each part does. You review and correct in natural language.

### The Professional's Workflow:
```
1. Talk to customer → understand use cases
2. Design the solution architecture (draw the diagram)
3. Write the specification in natural language
4. Define unit tests for each component
5. Let AI coding agent build the microservices
6. Run tests → if pass, commit; if fail, update spec and regenerate
```

> **"If you outsource the specification to Claude and just say 'build me a customer support system,' everyone gets the same generic solution. Nobody will pay you for that. Your value comes from writing specifications that are unique to the business context."**

### Software Engineer's New Role:
- Specifying correctly
- Writing tests that catch errors
- Anticipating problems
- Knowing the codebase structure (where functionality lives)
- Reviewing AI-generated natural language descriptions of code

---

## 18. Key Takeaways & Lecture Rating

### Top 10 Takeaways:

1. **AI ≠ Buzzword** — Apply the three-question test before calling anything AI
2. **Input/Output Space Width** determines where AI is needed in a system
3. **AI lives at the interface layer** (CHI) more often than at the backend logic
4. **Natural language input/output → AI needed** (almost always)
5. **Default to non-AI solutions first** — every API call costs money
6. **Conversational commerce** is a massive, underexploited opportunity (especially in India)
7. **One transformer architecture now handles all modalities** (text, image, audio, code)
8. **Agentic AI = autonomy + tools + sub-agents** — the dominant paradigm for production systems
9. **Specification-driven development** is the new engineering skill — not coding
10. **Keep solutions simple** — simpler architectures are easier to maintain and more reliable

### Questions Raised in Class:

| # | Question | Prof's Response |
|---|----------|-----------------|
| 1 | "If an ML model can do a specific task, isn't it better than using a transformer?" | Yes — use the right tool. A simple CV model for image verification is cheaper/faster than calling a full LLM. Mix predictive + generative models. |
| 2 | "Hasn't 'vibe coding' just become typing requirements and running code without reviewing?" | That's *naive* vibe coding. Proper approach: write specs + unit tests clearly, let AI code, verify via tests (not code review). If code breaks, regenerate from updated spec rather than patching. |
| 3 | "What is the software engineer's role today?" | Specifying correctly + writing tests that catch errors. Your taste/judgment in anticipating problems is the irreplaceable skill. |

---

### Lecture Rating: **8.5 / 10**

| Criterion | Score | Comment |
|-----------|-------|---------|
| **Clarity** | 9/10 | Concepts explained with relatable real-world examples (hospital OPD, pizza ordering, barista bot) |
| **Depth** | 7/10 | Introductory lecture — wide coverage but shallow on technical details (expected for Lecture 1) |
| **Engagement** | 9/10 | Interactive polls, live demos, conversational tone, student Q&A throughout |
| **Practical Value** | 9/10 | Strong focus on industry applicability, cost-benefit thinking, real business opportunities |
| **Structure** | 8/10 | Clear progression from "What is AI?" → examples → frameworks → agentic systems → spec-driven dev. Some tangential discussions on Anthropic/Meta strategy could have been tighter. |

**Overall:** An excellent introductory lecture that sets the philosophical and practical foundation for the course. Prof. Subramani effectively reframes "deep learning" away from pure math/theory toward real-world engineering with LLMs and agentic systems. The emphasis on *specification-driven development* and *where AI fits in a system* provides an immediately actionable mental model.

---

## Mermaid Diagrams

### Diagram 1: The Three-Question AI Test

```mermaid
flowchart TD
    A["Does a human need significant<br>training to do this task?"] -->|YES| B["Was the system behavior learned<br>(not hard-coded)?"]
    A -->|NO| C["❌ Probably NOT AI"]
    B -->|YES| D["Can the system make autonomous<br>decisions with flexibility?"]
    B -->|NO| E["❌ Rule-Based System<br>(not AI)"]
    D -->|YES| F["✅ This IS AI"]
    D -->|NO| G["⚠️ Partial AI<br>(automated but not autonomous)"]
```

### Diagram 2: Input/Output Space Framework

```mermaid
quadrantChart
    title Input/Output Space → AI Necessity
    x-axis "Narrow Input" --> "Wide Input"
    y-axis "Narrow Output" --> "Wide Output"
    quadrant-1 "AI Essential"
    quadrant-2 "AI Likely Needed"
    quadrant-3 "Classical/Rule-Based"
    quadrant-4 "AI May Help"
    "Live Translation": [0.9, 0.9]
    "Pizza Order Form": [0.2, 0.2]
    "Voice-to-Action": [0.8, 0.3]
    "Hospital OPD Backend": [0.3, 0.3]
    "Conversational Commerce": [0.85, 0.85]
    "AC Thermostat": [0.15, 0.15]
```

### Diagram 3: Agentic AI System Architecture

```mermaid
flowchart TD
    User["👤 Human User"] <-->|"Natural Language<br>Conversation"| Agent["🤖 AI Agent<br>(Main Orchestrator)"]
    
    Agent --> Goals["📋 Goal Description<br>• Maximize revenue<br>• Maximize user satisfaction"]
    Agent --> Reasoning["🧠 Reasoning Engine<br>(LLM)"]
    Agent --> Actions["⚡ Action Engine<br>(MCP / Tool Calls)"]
    
    Agent <--> SA1["Sub-Agent 1<br>Upselling"]
    Agent <--> SA2["Sub-Agent 2<br>Cross-Selling"]
    Agent <--> SA3["Sub-Agent 3<br>Trend Analysis"]
    
    SA1 <--> DB1[("Menu DB")]
    SA2 <--> DB2[("Customer<br>History DB")]
    SA3 <--> DB3[("Regional<br>Trends DB")]
    Actions <--> DB4[("Staff DB")]
    Actions <--> API["🌐 External APIs"]
    
    style Agent fill:#4A90D9,color:#fff
    style SA1 fill:#7BC67E,color:#fff
    style SA2 fill:#7BC67E,color:#fff
    style SA3 fill:#7BC67E,color:#fff
```

### Diagram 4: Customer Support GenAI Workflow

```mermaid
flowchart TD
    CQ["Customer Query<br>'I received rotten apples'"] --> ID["Intent Detection"]
    
    ID -->|"Simple Query"| DR["Direct AI Response<br>(tool call → response)"]
    ID -->|"Complex Query"| AA["AI-Assisted Agent"]
    ID -->|"Critical/Unknown"| HA["👤 Human Agent<br>(Escalation)"]
    
    AA --> OL["Order Lookup<br>Sub-Agent"]
    AA --> FD["Fraud Detection<br>Sub-Agent"]
    AA --> IV["Image Verification<br>Sub-Agent (CV Model)"]
    
    OL --> GR["Generate Response"]
    FD --> GR
    IV --> GR
    DR --> SC["Satisfaction Check"]
    GR --> SC
    
    SC -->|"Satisfied"| CC["✅ Case Closed"]
    SC -->|"Not Satisfied"| HA
    
    style ID fill:#FFB74D,color:#000
    style AA fill:#4A90D9,color:#fff
    style HA fill:#EF5350,color:#fff
    style CC fill:#66BB6A,color:#fff
```

### Diagram 5: Specification-Driven Development Workflow

```mermaid
flowchart LR
    A["1. Understand<br>Business Needs"] --> B["2. Architect<br>Solution"]
    B --> C["3. Write<br>Specification"]
    C --> D["4. Define<br>Unit Tests"]
    D --> E["5. AI Agent<br>Writes Code"]
    E --> F{"6. Tests<br>Pass?"}
    F -->|"YES"| G["7. Commit"]
    F -->|"NO"| C
    
    style A fill:#9C27B0,color:#fff
    style C fill:#FF9800,color:#fff
    style D fill:#FF9800,color:#fff
    style E fill:#4CAF50,color:#fff
    style G fill:#2196F3,color:#fff
```

---

*Notes generated from VTT transcript. Some portions may have minor transcription artifacts from speech-to-text.*
