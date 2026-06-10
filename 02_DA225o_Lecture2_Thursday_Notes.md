# DA 225o Deep Learning (Summer 2026) — Lecture 2 Notes (Thursday Session)

**Course:** DA 225o Deep Learning  
**Session:** Thursday Session (Lecture 2)  
**Institution:** Indian Institute of Science (IISc), Bangalore  
**Department:** Computational and Data Sciences (CDS)  
**Instructor:** Prof. Deepak Subramani  
**Lecture Duration:** ~1 hour 13 minutes  

---

## Table of Contents

1. [Recap of Lecture 1](#1-recap-of-lecture-1)
2. [Predictive AI vs Generative AI — The Key Distinction](#2-predictive-ai-vs-generative-ai--the-key-distinction)
3. [Autoregressive Generation — How LLMs Produce Output](#3-autoregressive-generation--how-llms-produce-output)
4. [The Output Space Explosion](#4-the-output-space-explosion)
5. [Taming the Machine — The Core Training Challenge](#5-taming-the-machine--the-core-training-challenge)
6. [Language Models, LLMs, and GPT — Terminology Demystified](#6-language-models-llms-and-gpt--terminology-demystified)
7. [Diffusion Models vs Autoregressive Models](#7-diffusion-models-vs-autoregressive-models)
8. [Common Generative AI Task Types](#8-common-generative-ai-task-types)
9. [Foundation Models and Pre-Training](#9-foundation-models-and-pre-training)
10. [Post-Training — Making Models Useful](#10-post-training--making-models-useful)
11. [Three Ways to Adapt a Base Model](#11-three-ways-to-adapt-a-base-model)
12. [Generalization in the Age of Internet-Scale Training](#12-generalization-in-the-age-of-internet-scale-training)
13. [The 6-Step AI Problem-Solving Workflow](#13-the-6-step-ai-problem-solving-workflow)
14. [Specification-Driven Development (SDD)](#14-specification-driven-development-sdd)
15. [LLM Ops — Deployment, Monitoring, and Retraining](#15-llm-ops--deployment-monitoring-and-retraining)
16. [Key Takeaways & Lecture Rating](#16-key-takeaways--lecture-rating)

---

## 1. Recap of Lecture 1

Prof. Subramani briefly recapped the Saturday session:
- Introduced the concept of AI and **3 questions** to identify if a task is AI
- Walked through multiple examples of how to **architect an AI solution** end-to-end
- Identified tasks within workflows that need AI vs. traditional software
- Introduced the **input/output mental model** for machine learning
- Discussed different data modalities (tabular, time series, image, video, text, audio, graph, scientific)

---

## 2. Predictive AI vs Generative AI — The Key Distinction

### Predictive AI

| Property | Description |
|----------|-------------|
| **Input** | Any data modality (tabular, time series, image, video, text, audio, graph, scientific) |
| **Output** | A **fixed-dimensional** continuous or categorical variable |
| **Examples** | Classification (C classes), regression (predict K numbers), grid prediction |
| **Key Constraint** | Output length/dimension is **fixed at training time** |

**Example:** Loan default prediction — tabular data (age, job, degree, credit cards, marital status) → binary output (default / no default) or a continuous number (max loan amount).

> Even if one feature in a row is a text document (e.g., a legal opinion on a house), the *overall task* output remains fixed-dimensional.

### Generative AI

| Property | Description |
|----------|-------------|
| **Input** | Any data modality (same as predictive) |
| **Output** | An **infinite-dimensional** (variable-length) output space |
| **Examples** | Text generation, image generation, audio generation, video generation |
| **Key Constraint** | Output length is **NOT fixed** — determined at generation time |

**The fundamental distinction:**

```
┌──────────────────────────────────────────────────────────────────┐
│                  PREDICTIVE AI vs GENERATIVE AI                   │
│                                                                  │
│  Predictive AI:  Input (any modality) → Fixed-dim output         │
│                  Output dimension decided at TRAINING time        │
│                  (classification, regression)                     │
│                                                                  │
│  Generative AI:  Input (any modality) → Variable-length output   │
│                  Output dimension decided at GENERATION time      │
│                  (text, image, audio, video, code)               │
└──────────────────────────────────────────────────────────────────┘
```

### Structured vs Unstructured Data

| Data Type | Examples | Properties |
|-----------|----------|------------|
| **Structured** | Tabular, time series | Fixed dimensions, known schema |
| **Unstructured** | Text, image, video, audio | Variable dimensions (same scene at 1MP vs 60MP; text can be 10 or 10,000 words) |

---

## 3. Autoregressive Generation — How LLMs Produce Output

### The Core Loop

The transformer model generates output **one token at a time** in a loop:

```
Step 1: Input tokens (prompt) → Transformer → Next token predicted
Step 2: Input tokens + generated token 1 → Transformer → Next token predicted
Step 3: Input tokens + generated tokens 1,2 → Transformer → Next token predicted
...
Repeat until STOP condition
```

### How Next Token is Selected
- The model performs a **softmax over the vocabulary** (e.g., 20,000 words)
- This produces a probability distribution over all possible next tokens
- One token is selected (sampled or greedy-decoded)

### Stopping Conditions (2 ways)

| Condition | Description |
|-----------|-------------|
| **Max length hit** | Pre-specified maximum sequence length reached |
| **EOS token generated** | Special "End of Sentence" token produced by the model |

### Why "Autoregressive"?
- "Auto" = on its own, self-feeding
- The model's own output becomes part of its next input
- NOT related to regression in the statistical sense
- Simply means: generate → feed back → generate → feed back → ...

```
┌─────────────────────────────────────────────────────┐
│          AUTOREGRESSIVE GENERATION LOOP              │
│                                                     │
│  ┌──────────┐                                       │
│  │  Prompt  │──────┐                                │
│  │ (tokens) │      │                                │
│  └──────────┘      ▼                                │
│              ┌─────────────┐                        │
│              │ TRANSFORMER │                        │
│              │   MODEL     │                        │
│              └──────┬──────┘                        │
│                     │                               │
│                     ▼                               │
│              ┌─────────────┐                        │
│              │  Softmax    │                        │
│              │  over       │                        │
│              │  Vocabulary │                        │
│              └──────┬──────┘                        │
│                     │                               │
│                     ▼                               │
│              ┌─────────────┐      ┌──────────┐     │
│              │ Next Token  │─────►│ Append   │     │
│              │ Generated   │      │ to input │──┐  │
│              └─────────────┘      └──────────┘  │  │
│                     │                           │  │
│              ┌──────▼──────┐                    │  │
│              │ EOS token?  │     NO             │  │
│              │ Max length? │──────────────────────  │
│              └──────┬──────┘                        │
│                     │ YES                           │
│                     ▼                               │
│              ┌─────────────┐                        │
│              │    STOP     │                        │
│              └─────────────┘                        │
└─────────────────────────────────────────────────────┘
```

---

## 4. The Output Space Explosion

### Mathematical Illustration

With a vocabulary of 20,000 words:
- A **3-word** sentence: $20{,}000^3$ possible combinations
- A **5-word** sentence: $20{,}000^5$ possible combinations
- With vocabulary 200,000 and length 56: $200{,}000^{56}$ possible outputs

> This combinatorial explosion is why we call the output space "effectively infinite" — even though we're on finite-state digital computers.

### Key Insight
- The output space grows **exponentially** with sequence length
- Even a modest vocabulary creates an astronomical number of possible outputs
- This is what makes generative AI fundamentally different from predictive AI

---

## 5. Taming the Machine — The Core Training Challenge

> **"The whole job in deep learning, in training these transformer models, is to TAME this machine."**

### The Problem
An untrained transformer can generate **any** combination of tokens from the vocabulary — complete gibberish, nonsensical sequences, anything.

### The Goal
Control the generation so that:
1. The next token is a **meaningful continuation** of the previous tokens
2. The generated sequence **makes sense to humans**
3. The output is **useful and aligned** with what was asked

### The Process
This "taming" happens through **training** — specifically through pre-training and post-training (discussed later in the lecture).

---

## 6. Language Models, LLMs, and GPT — Terminology Demystified

### Language Model
A generative model that produces tokens from a **language vocabulary** (word tokens).

### Why "Language" Model?
- Generates from a language vocabulary → **language model**
- Generates from an image vocabulary (pixels/patches) → **image model**
- Generates from an audio vocabulary (audio tokens) → **audio model**
- Generates from mixed vocabularies → **multimodal model**

### Why "Large"?
- The neural network (transformer) has a **very large number of parameters**
- Scale definition is relative to the era:
  - 2026: Large ≈ 5–10+ billion parameters; Small ≈ < 3 billion
  - 10 years ago: 3 billion would have been "large"

### GPT = Generative Pre-trained Transformer
| Letter | Meaning |
|--------|---------|
| **G** | Generative — produces sequences of tokens |
| **P** | Pre-trained — trained on vast data before deployment |
| **T** | Transformer — the neural network architecture used |

---

## 7. Diffusion Models vs Autoregressive Models

Two fundamentally different approaches to generative modeling:

| Property | Autoregressive | Diffusion |
|----------|---------------|-----------|
| **Generation method** | One token at a time, sequentially | All tokens simultaneously, in one shot |
| **Process** | Loop (predict next → append → repeat) | Denoising (start from noise → refine to output) |
| **Ordering** | Sequential (temporal/spatial) | No sequential ordering required |
| **Originally dominant for** | Text (language models) | Images |
| **Current state (2026)** | Used for BOTH text and images | Used for BOTH text and images |

### The Ghibli Moment
- The viral "convert my photo to Studio Ghibli style" trend marked the breakthrough of **autoregressive image generation**
- OpenAI's ImageGen and Grok's image model are **autoregressive + diffusion** hybrids
- Before this, diffusion was the dominant method for image generation
- Today, both approaches are used for both text and image generation

### Core Technology
In both cases, the underlying deep learning model is the **Transformer** architecture.

```
┌────────────────────────────────────────────────┐
│       TWO MODES OF GENERATIVE MODELING         │
│                                                │
│  AUTOREGRESSIVE:                               │
│  [T1] → [T2] → [T3] → [T4] → ... → [EOS]    │
│  Sequential, one at a time                     │
│                                                │
│  DIFFUSION:                                    │
│  [NOISE] ──denoise──► [FULL OUTPUT]            │
│  ░░░░░░  ──────────►  🖼️ Complete image       │
│  All at once, through iterative refinement     │
│                                                │
│  Both powered by: TRANSFORMER architecture     │
└────────────────────────────────────────────────┘
```

---

## 8. Common Generative AI Task Types

| Input | Output | Example | Notes |
|-------|--------|---------|-------|
| Text | Text | ChatGPT conversation | Most common GenAI application |
| Text | Image/Video | "Generate a sunset over mountains" | Text-to-image models |
| Image | Text | Image captioning, VQA | Vision-Language Models |
| Image | Image | Style transfer, Ghibli conversion | Image-to-image |
| Text | Audio | Text-to-speech | Speech synthesis |
| Audio | Text | Speech-to-text | Transcription |
| Text | Code | Claude Code, GitHub Copilot | Code is text with more structure |

### Important Insight: Image → One Fixed Word = Classification!

> **Question posed to class:** If image → text, but text is always ONE word from a predefined set, what is that called?

> **Answer:** **Classification** — a predictive AI task disguised as image-to-text.

- When output is unrestricted text → **generative AI** (VLM task)
- When output is fixed categories → **predictive AI** (classification)
- You *can* use a generative model for classification, but it's "bringing a big gun for a small fight"
- All of classical computer vision (classification, bounding boxes, segmentation) can now be framed as **Vision-Language Model tasks** (image → text description)

### Code Generation — A Special Case
- Code is text, so code generation = text-to-text task
- But code has **more structure** than natural language (syntax rules, grammar constraints)
- The output space is **more tameable** for code than for free-form natural language
- This is why models trained for code generation (like Claude) can be controlled more easily

---

## 9. Foundation Models and Pre-Training

### What is a Foundation Model?
> A **large-scale AI model** that has been **pre-trained on vast amounts of diverse data** to develop broad capabilities.

Also called: **base model**

### Pre-Training Tasks

| Task | Description | Example |
|------|-------------|---------|
| **Fill in the blanks** (Masked LM) | Predict missing tokens in a sequence | "IISc is located in ____" → "Bangalore" |
| **Next word completion** | Predict the next token given context | "Large scale AI model" → "trained" → "on" |
| **Image completion** | Fill in missing parts of an image | Inpainting |
| **Audio completion** | Complete audio sequences | Continue a melody |

### What Base Models Are Good At
- Completing sentences
- Broad knowledge (general facts)
- Basic pattern recognition

### What Base Models Are NOT Good At (initially)
- Following specific instructions precisely
- Answering factual questions correctly
- Performing tasks in the exact manner a user wants
- Reasoning (without post-training)

---

## 10. Post-Training — Making Models Useful

### The Origin Story
1. Early ChatGPT (2021–2022) often gave wrong answers
2. Users posted screenshots of failure modes on social media (free feedback!)
3. Labs realized this feedback was valuable
4. Labs hired dedicated annotators to provide systematic feedback
5. **Post-training** was born: further fine-tune the base model so human feedback is always positive

### What is Post-Training?
The process of making a pre-trained base model actually useful by:
1. **Instruction Fine-Tuning** — training on (instruction, correct response) pairs
2. **RLHF (Reinforcement Learning from Human Feedback)** — reward signals from human preferences
3. Fixing major failure modes (arithmetic, counting letters, etc.)

### Pre-Training vs Post-Training

| Aspect | Pre-Training | Post-Training |
|--------|-------------|---------------|
| **Goal** | Broad knowledge, pattern completion | Task-specific behavior, instruction following |
| **Data** | Internet-scale diverse data | Curated instruction-response pairs, human feedback |
| **Scale** | Massive compute, massive data | Smaller data, reward-based systems |
| **Analogy** | Education (broad knowledge) | Job training (specific skills) |
| **Who does it** | Same company (Anthropic, OpenAI, Google) | Same company |

### Model Specializations Through Post-Training

| Model Family | Specialization | Reason |
|-------------|---------------|--------|
| **Claude** (Anthropic) | Code generation | Post-trained extensively on coding tasks; developers on staff |
| **Gemini** (Google) | Question answering, search | Google's core business is search |
| **GPT** (OpenAI) | General-purpose, reasoning | Broad post-training |
| **Grok** (xAI) | General-purpose | Newer entrant |
| **DeepSeek** | Reasoning | Distilled from Claude/OpenAI outputs, then enhanced |

### Q&A Highlights

**Q: How do they ensure feedback for post-training is genuine?**  
A: They hire dedicated annotators through gig platforms (like Amazon Mechanical Turk). Domain experts are contacted via LinkedIn to evaluate AI model outputs in their field.

**Q: Can post-training give reasoning abilities?**  
A: Yes. If you provide reasoning input-output examples during post-training, the model becomes a reasoning model. DeepSeek initially "distilled" reasoning from Claude/OpenAI models (prompted larger models, got correct reasoning traces, fine-tuned on those). They then developed beyond this starting point.

**Q: Fine-tuning a small model on medical data won't make it "know" medicine?**  
A: Correct. Factual knowledge must come from pre-training data. Fine-tuning teaches *how* to respond, not *what* to know.

---

## 11. Three Ways to Adapt a Base Model

Once you have a pre-trained foundation model, three approaches to make it perform specific tasks:

```
┌─────────────────────────────────────────────────────────────────┐
│         THREE WAYS TO ADAPT A FOUNDATION MODEL                   │
│                                                                  │
│  1. PROMPT ENGINEERING                                           │
│     └─ Ask the model in a specific manner                        │
│     └─ No model modification needed                              │
│     └─ Like coding in natural language                           │
│                                                                  │
│  2. RETRIEVAL AUGMENTED GENERATION (RAG)                         │
│     └─ Retrieve relevant info from databases                     │
│     └─ Include retrieved info in the prompt                      │
│     └─ Model answers using provided context                      │
│     └─ Solves factual accuracy without retraining                │
│                                                                  │
│  3. FINE-TUNING                                                  │
│     └─ Actually modify model weights                             │
│     └─ Train on domain-specific data                             │
│     └─ Last resort (most expensive)                              │
│     └─ Needed when prompting + RAG fail                          │
└─────────────────────────────────────────────────────────────────┘
```

### Decision Hierarchy
Try them in order: **Prompt Engineering → RAG → Fine-Tuning** (increasing cost and effort)

| Approach | When to Use | Cost |
|----------|------------|------|
| **Prompt Engineering** | Model has the knowledge, just needs the right framing | Low (no retraining) |
| **RAG** | Model needs facts/data it doesn't have in weights | Medium (database + retrieval system) |
| **Fine-Tuning** | Neither prompting nor RAG achieves desired behavior | High (compute + data curation) |

---

## 12. Generalization in the Age of Internet-Scale Training

### What is Generalization?
The ability of a model to give correct answers in **novel situations** not seen during training.

### The Key Insight (2026)

> **"Today, in the world of large models, the generalization question is moot."**

Why?
- Models are trained on **internet-scale data** (almost all human-produced content)
- The set of activities most humans do is **already covered** within that training data
- For most users, the model appears to have "general intelligence" because their tasks fall within the training distribution
- Almost everything is **interpolation** — no extrapolation needed

### Where Models Still Fail
- The **absolute best** in a domain (top 1% expert knowledge)
- **Novel scientific discoveries** not yet in any dataset
- **Highly specialized** edge cases (e.g., a top surgeon's clinical judgment vs. standard protocols)

### Analogy
> "98% of doctors might say 'put a plaster on the fracture.' The top doctor looks at clinical symptoms and says 'no plaster needed.' That top-level knowledge is still not in these models."

---

## 13. The 6-Step AI Problem-Solving Workflow

> **"I want all of you to memorize this 6-step workflow."**

### The Complete Workflow

```
┌───────────────────────────────────────────────────────────────┐
│              6-STEP AI PROBLEM-SOLVING WORKFLOW                 │
│                                                                │
│  STEP 1: FRAME THE AI PROBLEM                                  │
│  ├─ Identify the business need                                 │
│  ├─ Break into sub-problems                                    │
│  ├─ Determine which sub-problems need AI                       │
│  ├─ Establish current baseline for each                        │
│  └─ Define success metrics (F1, latency, cost)                 │
│                                                                │
│  STEP 2: GATHER & PREPARE DATA                                 │
│  ├─ Collect data from relevant teams/databases                 │
│  ├─ Clean and prepare for ML task                              │
│  └─ Understand input-output modalities                         │
│                                                                │
│  STEP 3: EXPLORE & MODEL                                       │
│  ├─ Survey state-of-the-art models (10-20 options)             │
│  ├─ Run baselines with cross-validation                        │
│  ├─ Try: prompt engineering → RAG → fine-tuning                │
│  ├─ Or: context engineering / dev from scratch                 │
│  └─ Tabulate results against success metrics                   │
│                                                                │
│  STEP 4: ASSEMBLE & COMMUNICATE                                │
│  ├─ Integrate sub-solutions end-to-end                         │
│  ├─ Tabulate metrics                                           │
│  ├─ Build stakeholder trust                                    │
│  └─ Tell the DATA STORY (presentations matter!)                │
│                                                                │
│  STEP 5: DEPLOY (LLM Ops / ML Ops / AI Ops)                   │
│  ├─ Deploy to production                                       │
│  ├─ Set up monitoring                                          │
│  └─ Maintain history (prompts, models, data)                   │
│                                                                │
│  STEP 6: MONITOR & RETRAIN                                     │
│  ├─ Watch for data drift                                       │
│  ├─ Track success metrics over time                            │
│  ├─ Retrain/reprompt as needed                                 │
│  └─ Loop back to Step 1 if business needs change               │
└───────────────────────────────────────────────────────────────┘
```

### Role Mapping

| Step | Responsibility | AI Can Help? |
|------|---------------|-------------|
| **Step 1: Frame problem** | Product Manager / Solution Architect | Partially (brainstorming) |
| **Steps 2-3: R&D** | Previously: SDE/ML Engineer | **YES — Cloud Code / SDD** |
| **Step 4: Communicate** | YOU (human presentation skills) | Slide generation, but NOT delivery |
| **Step 5-6: Deploy & Monitor** | DevOps / ML Ops | Partially automated |

### The Specification → Story Framework

Your job as a professional is now concentrated at two bookends:
1. **Specification** (Steps 1) — defining what to build
2. **Story** (Step 4) — convincing stakeholders it works

Everything in between (Steps 2-3) can be handled by agentic AI coding systems.

---

## 14. Specification-Driven Development (SDD)

### Definition
> **SDD** = The practice of writing detailed natural language specifications, then having an AI coding agent (like Claude Code) execute the development based on those specifications.

### SDD vs Vibe Coding

| Aspect | Vibe Coding | Specification-Driven Development |
|--------|-------------|----------------------------------|
| **Approach** | Type requirement, hope it works | Write detailed spec + unit tests, iterate |
| **When it breaks** | Confusion, costly debugging loops | Update spec, regenerate from scratch |
| **Quality** | Inconsistent | Systematic, testable |
| **Skill required** | Minimal | Specification writing, test design, architecture |

### What Changed (2 years ago vs today)

| Then (2024) | Now (2026) |
|-------------|------------|
| Needed to know pandas, Power BI, Python | Specify in natural language |
| Manually coded data cleaning | Cloud Code does it |
| Hand-coded model training loops | Specify the task, agent trains |
| Had to know cross-validation code | Specify "use cross-validation," agent implements |

### The Tools

- **Claude Code** — Anthropic's agentic coding framework
- Used for Steps 2–4 of the 6-step workflow
- Given a specification, it: gathers data, cleans it, explores models, runs baselines, assembles solutions
- Also: Cloud Code can do `/init` to understand an existing codebase

### Homework Assignment

> Think about a task you want to solve at your current job, startup idea, or community need (e.g., apartment association scheduling app). Frame it using the 6-step workflow:
> 1. Identify the business need
> 2. Break into sub-problems
> 3. For each, identify: Is it an AI sub-problem? What's the input/output? Is output finite or infinite dimensional?
> 4. Define success metrics
> 5. Think like a product owner

---

## 15. LLM Ops — Deployment, Monitoring, and Retraining

### What to Maintain (History Tracking)

| Asset | Why Track It |
|-------|-------------|
| **Data versions** | Know which data trained which model |
| **Model versions** | Roll back if new model performs worse |
| **Prompt versions** | Prompts drift; need to know what worked when |
| **API versions** | Frontier model APIs change; behavior can shift |

### Data Drift
- Customer behavior changes over time
- Types of complaints evolve
- New product categories emerge
- A model trained on old data becomes **stale**

### When to Retrain
- Success metrics declining
- Business goals changing
- Customer profile shifting
- New failure modes appearing

### The Monitoring Loop
```
Deploy → Monitor metrics → Detect drift → Retrain/Reprompt → Redeploy → Monitor...
```

This can loop back to Step 1 entirely (redefine the problem if the business need has changed).

---

## 16. Key Takeaways & Lecture Rating

### Top 10 Takeaways

1. **Predictive AI** = fixed-dimensional output; **Generative AI** = variable-length (infinite-dimensional) output
2. **Autoregressive generation** = produce one token at a time in a loop (softmax over vocabulary)
3. **Stopping** happens via EOS token or max-length limit
4. **The training challenge** is to "tame" a machine that could produce any sequence into one that produces useful sequences
5. **LLM = Large Language Model** — "Large" = many parameters, "Language" = generates from language vocabulary
6. **Two generation paradigms**: Autoregressive (sequential) and Diffusion (all-at-once denoising) — both use Transformers
7. **Foundation models** = pre-trained on vast diverse data for broad capabilities; post-trained for specific behaviors
8. **Three adaptation methods** (in order of preference): Prompt Engineering → RAG → Fine-Tuning
9. **The 6-step workflow** is the professional framework: Frame → Data → Model → Communicate → Deploy → Monitor
10. **SDD replaces raw coding** — your value is in specification + storytelling, not in writing code

### Questions Raised in Class

| # | Question | Prof's Response |
|---|----------|-----------------|
| 1 | How do labs distinguish genuine feedback for post-training? | They hire dedicated annotators on gig platforms; experts contacted via LinkedIn for domain-specific evaluation |
| 2 | Can post-training give reasoning abilities? | Yes — DeepSeek did this by distilling reasoning from Claude/OpenAI, then extending beyond |
| 3 | Won't fine-tuning a small model on medical data make it know medicine? | No — factual knowledge must come from pre-training. Fine-tuning teaches format, not facts. |
| 4 | When can a model "generalize"? | For most human tasks, the question is moot — internet-scale training covers almost everything. True novelty (top 1% expertise) is still beyond these models. |

---

### Lecture Rating: **8.0 / 10**

| Criterion | Score | Comment |
|-----------|-------|---------|
| **Clarity** | 9/10 | Excellent progressive build-up from predictive → generative → autoregressive → LLM terminology. The "taming the machine" metaphor is memorable. |
| **Depth** | 8/10 | Good technical depth for a Lecture 2 — vocabulary size explosions, autoregressive loops, diffusion vs AR, pre/post-training distinction all covered with precision. |
| **Engagement** | 7/10 | Less interactive than Lecture 1 (fewer polls/demos); mostly didactic. Some Q&A breaks maintained engagement. |
| **Practical Value** | 8/10 | The 6-step workflow is immediately applicable. Clear connection between theory and professional practice. |
| **Structure** | 8/10 | Well-structured: Theory (AI types, generation) → Terminology (LLM, GPT, foundation model) → Practice (6-step workflow, SDD). Minor tangents on DeepSeek/China and presentation skills were slightly off-track but relevant. |

**Overall:** A strong conceptual lecture that builds the mental model for understanding how modern AI systems work. The lecture successfully bridges the gap between "what is a language model?" and "how do I use one professionally?" The 6-step workflow provides an actionable framework that ties the theory to practice.

---

## Mermaid Diagrams

### Diagram 1: Predictive vs Generative AI

```mermaid
flowchart LR
    subgraph "Predictive AI"
        PI["Any Input Modality<br>(tabular, image, text, etc.)"] --> PM["ML Model<br>(XGBoost, CNN, etc.)"]
        PM --> PO["Fixed-Dim Output<br>• Class label<br>• K numbers<br>• Grid values"]
    end
    
    subgraph "Generative AI"
        GI["Any Input Modality<br>(prompt: text, image, etc.)"] --> GM["Transformer<br>(LLM / Diffusion)"]
        GM --> GO["Variable-Length Output<br>• Text (any length)<br>• Image (any resolution)<br>• Audio (any duration)"]
    end
    
    style PO fill:#FFB74D,color:#000
    style GO fill:#4FC3F7,color:#000
```

### Diagram 2: Autoregressive Generation Process

```mermaid
sequenceDiagram
    participant U as User Prompt
    participant T as Transformer
    participant V as Vocabulary (20K)
    participant O as Output Sequence
    
    U->>T: Input tokens
    T->>V: Softmax → probability distribution
    V->>O: Token 1 selected
    O->>T: Input tokens + Token 1
    T->>V: Softmax → probability distribution
    V->>O: Token 2 selected
    O->>T: Input tokens + Tokens 1,2
    T->>V: Softmax → probability distribution
    V->>O: Token 3 (EOS) → STOP
```

### Diagram 3: Foundation Model Training Pipeline

```mermaid
flowchart TD
    subgraph "PRE-TRAINING"
        D["Internet-Scale Data<br>(text, images, code, audio)"] --> PT["Pre-Training Tasks<br>• Fill in blanks (MLM)<br>• Next token completion<br>• Image inpainting"]
        PT --> BM["Base / Foundation Model<br>(broad capabilities)"]
    end
    
    subgraph "POST-TRAINING"
        BM --> IFT["Instruction Fine-Tuning<br>(instruction → correct response pairs)"]
        IFT --> RLHF["RLHF<br>(human preference signals)"]
        RLHF --> FM["Deployed Model<br>(Claude, GPT, Gemini, Grok)"]
    end
    
    subgraph "USER ADAPTATION"
        FM --> PE["1. Prompt Engineering"]
        FM --> RAG["2. RAG<br>(Retrieve + Augment)"]
        FM --> FT["3. Fine-Tuning<br>(last resort)"]
    end
    
    style BM fill:#FF9800,color:#fff
    style FM fill:#4CAF50,color:#fff
```

### Diagram 4: The 6-Step AI Workflow

```mermaid
flowchart TD
    S1["1. FRAME<br>Business need → AI sub-problems<br>Baseline + Success metrics"] --> S2["2. DATA<br>Gather, clean, prepare"]
    S2 --> S3["3. MODEL<br>Survey models, run experiments<br>Prompt eng / RAG / Fine-tune"]
    S3 --> S4["4. COMMUNICATE<br>Assemble solution<br>Tell the data story"]
    S4 --> S5["5. DEPLOY<br>LLM Ops / ML Ops<br>Production deployment"]
    S5 --> S6["6. MONITOR<br>Track drift, retrain<br>Maintain prompt/model/data history"]
    S6 -->|"Drift detected"| S1
    
    S1 -.- SP["📋 SPECIFICATION<br>(Your job)"]
    S4 -.- ST["📖 STORY<br>(Your job)"]
    S2 -.- AI["🤖 AI AGENT<br>(Cloud Code does this)"]
    S3 -.- AI
    
    style S1 fill:#9C27B0,color:#fff
    style S4 fill:#9C27B0,color:#fff
    style S2 fill:#4CAF50,color:#fff
    style S3 fill:#4CAF50,color:#fff
    style S5 fill:#FF5722,color:#fff
    style S6 fill:#FF5722,color:#fff
```

### Diagram 5: SDD vs Traditional Development

```mermaid
flowchart LR
    subgraph "Traditional (2024)"
        T1["Requirement"] --> T2["Learn pandas/Python"]
        T2 --> T3["Write code manually"]
        T3 --> T4["Debug & iterate"]
        T4 --> T5["Deploy"]
    end
    
    subgraph "SDD (2026)"
        S1["Specification<br>(natural language)"] --> S2["Cloud Code Agent<br>executes spec"]
        S2 --> S3{"Tests pass?"}
        S3 -->|No| S1
        S3 -->|Yes| S4["Deploy"]
    end
    
    style T2 fill:#EF5350,color:#fff
    style T3 fill:#EF5350,color:#fff
    style T4 fill:#EF5350,color:#fff
    style S2 fill:#66BB6A,color:#fff
```

---

*Notes generated from VTT transcript of DA 225o Thursday session. Some portions may have minor transcription artifacts from speech-to-text.*
