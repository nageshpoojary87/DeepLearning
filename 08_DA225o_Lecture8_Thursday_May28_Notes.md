# DA225o Deep Learning — Lecture 8: Post-Training (RLHF) & Context Engineering (RAG)
## Thursday, May 28, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Recap: Full Transformer Pipeline](#1-recap-full-transformer-pipeline)
2. [Pre-Training Recap](#2-pre-training-recap)
3. [Post-Training: Supervised Fine-Tuning (SFT)](#3-post-training-supervised-fine-tuning-sft)
4. [Post-Training: Preference Fine-Tuning & RLHF](#4-post-training-preference-fine-tuning--rlhf)
5. [Reward Models & Verifiable Rewards](#5-reward-models--verifiable-rewards)
6. [Reinforcement Learning for LLMs](#6-reinforcement-learning-for-llms)
7. [SFT vs. RLHF — Cost & Capability Trade-offs](#7-sft-vs-rlhf--cost--capability-trade-offs)
8. [Context Engineering — Two Dominating Patterns](#8-context-engineering--two-dominating-patterns)
9. [Retrieval-Augmented Generation (RAG)](#9-retrieval-augmented-generation-rag)
10. [Sparse (Term-Based) vs. Dense (Embedding-Based) Retrieval](#10-sparse-term-based-vs-dense-embedding-based-retrieval)
11. [Vector Databases & ANN Algorithms](#11-vector-databases--ann-algorithms)
12. [Why Naive RAG Fails](#12-why-naive-rag-fails)
13. [Hybrid RAG & Re-Ranking](#13-hybrid-rag--re-ranking)
14. [Query Rewriting & HyDE](#14-query-rewriting--hyde)
15. [Key Questions from Class](#15-key-questions-from-class)
16. [Lecture Rating](#16-lecture-rating)

---

## 1. Recap: Full Transformer Pipeline

Professor Subramani opened with a comprehensive recap of the entire transformer architecture:

```mermaid
graph LR
    A[Input Text] --> B[Tokenization]
    B --> C[Embedding]
    C --> D[QKV Split → Multi-Head<br/>Masked Attention]
    D --> E[Concatenation]
    E --> F[Dense Layers +<br/>Skip Connections]
    F --> G[Layer Normalization]
    G --> H{Repeat N<br/>Transformer<br/>Blocks}
    H --> I[LM Head → Logits]
    I --> J[Temperature Scaling]
    J --> K[Softmax → Probabilities]
    K --> L[Top-K / Top-P Sampling]
    L --> M[Next Token]
```

### Decoder vs. Encoder Blocks

| Block Type | Attention Mask | Context |
|---|---|---|
| **Transformer Decoder** (GPT, Claude) | Causal mask — attend only to **upstream** tokens | Unidirectional (left-to-right) |
| **Transformer Encoder** (BERT) | No mask — attend to **all** tokens | Bidirectional |

> *"A transformer decoder block uses masked multi-head attention — each token's representation gets transformed only by attending to the tokens that are upstream of it."*

---

## 2. Pre-Training Recap

- **Task**: Next token prediction (self-supervised / unsupervised)
- **Loss**: Cross-entropy
- **Data**: Massive, diverse text corpus (Internet, Wikipedia, books, Reddit, YouTube comments, research articles, legal, medical data)
- **Starting point**: Randomly initialized weights
- **Difference between frontier models**: The **data mix** — which sources go in and in what proportions

> *"The core idea is that the pre-training task is simply next token prediction. There is no specific label — it's a corpus of text used for next token prediction."*

---

## 3. Post-Training: Supervised Fine-Tuning (SFT)

### What It Is
- Uses **human-labeled, task-specific data** (instruction-response pairs)
- Same mechanism as pre-training but on curated, domain-specific data
- Weights and biases of the model are updated

### Typical Tasks
- Text summarization
- Translation
- Code generation from specifications
- Instruction following

### Cost Problem
Using a concrete translation example:
- Expert translator can do ~5 sentence pairs per hour
- Cost: ~₹4,000/day → ₹100 per translation pair
- For 100,000 pairs → **₹1 crore** (₹100 lakh)
- Each pair requires: reading input, generating full translation, quality control

> *"Supervised fine tuning is very, very expensive because now you have to ask a human labeler to sit down and perform this task."*

---

## 4. Post-Training: Preference Fine-Tuning & RLHF

### The Key Insight: Cheaper Alternative to SFT

Instead of asking a human to **write** the correct answer, ask them to **compare** two answers:

| Approach | Human Effort | Cost per Unit |
|---|---|---|
| SFT (write full label) | Write complete translation | ~₹100/pair |
| Preference (compare outputs) | Read 2 options, pick better one | ~₹25/rating |

### How Preferences Are Collected
1. Model generates multiple responses (using stochastic sampling — temperature, top-K, top-P)
2. Human rates which response is better
3. This preference data trains a **reward model**

### Netflix Rating Analogy
- Pre-2018: Netflix used 1-5 star ratings → humans became "movie critics" and gave noisy ratings
- Post-2018: Switched to thumbs up/thumbs down (now 3 levels) → much cleaner signal
- **Key lesson**: Humans are better at **comparing** (A vs B) than at **absolute rating** (1-5 scale)

> *"Humans are good at comparing 2 things and saying this is better, that is worse. Such preference collection is cheaper to do."*

---

## 5. Reward Models & Verifiable Rewards

### Reward Model
- A **simpler classification model** (e.g., BERT — a predictive AI model, not generative)
- Trained on human preference data
- Takes model output as input → predicts human rating/preference
- **Replaces the human** in the feedback loop (scale + speed)
- Still noisy — but RL algorithms can handle noisy rewards

### Verifiable Rewards (Alternative to Reward Models)
- A **deterministic system** that checks if output is correct
- Use cases: math problems (known correct answers), code execution, physics reasoning
- No human or reward model needed — just verify against known ground truth

```mermaid
graph TD
    A[Reward Signal Sources] --> B[Human Feedback<br/>Most expensive, highest quality]
    A --> C[Reward Model<br/>Trained on human data, cheaper]
    A --> D[Verifiable Rewards<br/>Deterministic, cheapest for applicable tasks]
```

---

## 6. Reinforcement Learning for LLMs

### RL Framework Applied to LLMs

| RL Concept | LLM Equivalent |
|---|---|
| **Agent** | Language model |
| **Policy** | Weights and biases of the model |
| **Observation/State** | Input prompt |
| **Action** | Generated response |
| **Environment** | Reward model or verifiable reward system |
| **Reward** | Score/rating of the response |

### Why RL Works Here
- RL is designed for **sparse, late, noisy rewards** — exactly the situation we have
- Cross-entropy loss can't work with preference data (one reward for entire generated sequence)
- Algorithms like **PPO, DPO, GRPO** can update weights even with noisy reward signals

### Key Algorithms (mentioned, not detailed)
- **PPO** — Proximal Policy Optimization
- **DPO** — Direct Preference Optimization
- **GRPO** — Group Relative Policy Optimization
- Full understanding requires: Markov Decision Processes → POMDP → Bellman optimality (semester-long course)

> *"RL is a very tough job because the rewards are very sparse, late, and noisy. But fortunately, at the scale we operate with algorithms like PPO, GRPO — updating weights with noisy rewards seems to work fine."*

### SFT Fine-Tuning Hyperparameters
- **Learning rate**: Usually kept **lower** than pre-training
- **Parameter updates**: All parameters are updated (not frozen layers)
- Small subspace around current weights is approximately convex → SGD works

---

## 7. SFT vs. RLHF — Cost & Capability Trade-offs

| Dimension | SFT | RLHF/RLVR |
|---|---|---|
| **Data needed** | Human-written outputs (expensive) | Human preferences or verifiable rewards (cheaper) |
| **Scalability** | Limited by human labeling capacity | More scalable |
| **Signal type** | Token-level cross-entropy | Sequence-level reward |
| **Loss function** | Cross-entropy | RL objective (PPO/GRPO) |
| **When to use** | When you can afford labeled data | When preference/verification data is available |

---

## 8. Context Engineering — Two Dominating Patterns

### What a Model Needs to Solve a Task
1. **Good instructions** (prompt) — how to do the task
2. **Right context** — necessary information to do it correctly

### The Passbook Analogy
> *"If you ask your personal assistant to update your passbook, that's a vague instruction. They also need: which bank, location, account number, customer details — that's the context."*

### Two Patterns for Context Engineering

| Pattern | Mechanism | Description |
|---|---|---|
| **RAG** (Retrieval-Augmented Generation) | Retrieve from external memory | Add context by fetching relevant information from a database |
| **Agents** | Perceive, plan, act, verify | Use tools, environment, and memory to gather context dynamically |

### Evolution: Naive RAG → Hybrid RAG → Agentic RAG
- **Agentic RAG** is the current best practice — combines retrieval with agent capabilities

---

## 9. Retrieval-Augmented Generation (RAG)

### Core Architecture

```mermaid
graph TD
    A[User Prompt] --> B[Retriever]
    C[External Memory<br/>Documents, Tables,<br/>Chat History] --> B
    B --> D[Retrieved Context<br/>Relevant Chunks]
    D --> E[Augmented Prompt<br/>= Original Prompt + Context]
    E --> F[Generative Model<br/>LLM]
    F --> G[Response]
```

### Retriever Has Two Jobs
1. **Indexing** — process and store external memory for efficient search
2. **Querying** — find relevant chunks for a given user query

### Why Not Just Provide the Entire Database?
- Option 1: Give full database as context → 30 trillion tokens → 30T² attention = **computationally impossible**
- Option 2: Fine-tune on the database → $500M and 3 weeks per query = **absurdly expensive**
- Solution: **Efficient chunking and retrieval** of only relevant parts

### Information Retrieval — A 100-Year-Old Science
> *"Information retrieval has been around for at least 100 years. The first retrieval system was described in 1920. The core idea hasn't changed: rank documents based on how relevant they are to a given query."*

---

## 10. Sparse (Term-Based) vs. Dense (Embedding-Based) Retrieval

### Comparison

| Feature | Sparse / Term-Based | Dense / Embedding-Based |
|---|---|---|
| **Also called** | Lexical retrieval | Semantic retrieval |
| **Mechanism** | Match exact words/terms | Match meaning via embeddings |
| **Representation** | One-hot vectors, TF-IDF | Dense embedding vectors |
| **Tools** | Elasticsearch, BM25 | Vector databases (Chroma, FAISS, Pinecone) |
| **Strengths** | Fast, no GPU needed, great for rare terms | Handles synonyms, cross-lingual, semantic similarity |
| **Weakness** | "hot dog" matches "dog" query | Requires embedding model + GPU |

### TF-IDF & BM25
- **TF-IDF**: Term Frequency × Inverse Document Frequency — classic NLP scoring
- **BM25**: Best Matching 25 — adjusts IDF for document length; powers Elasticsearch
- BM25 has been iterating since ~1980-1997; still production-grade

### The Hot Dog Problem
> *"If I search for 'brown coloured dog', I don't want 'hot dog' to get retrieved. Hot dog is a completely different concept. Term-based retrieval would return it — that's why we need semantic retrieval."*

### Embedding-Based Retrieval (Dense)
1. **Indexing**: Split documents → Pass through embedding model → Store in vector database
2. **Querying**: Embed query → Cosine similarity with stored embeddings → Return top-K matches

---

## 11. Vector Databases & ANN Algorithms

### Popular Vector Databases
| Database | Key Feature |
|---|---|
| **Chroma** | Popular in tutorials; good for learning |
| **FAISS** (Facebook) | IVF + PQ backend; billion-vector scale |
| **Milvus** | HNSW-based; production-grade |
| **Qdrant** | Open-source, high-performance |
| **Pinecone** | Proprietary; powerful ANN; risk-averse choice |
| **Redis** | Existing infrastructure; supports hybrid search |
| **Weaviate (W8)** | Production standard with Cohere re-ranking |

### Approximate Nearest Neighbor (ANN) Algorithms

| Algorithm | Mechanism | Trade-off |
|---|---|---|
| **LSH** (Locality-Sensitive Hashing) | Hashes similar vectors into same buckets | Speed ↑, Accuracy ↓ |
| **HNSW** (Hierarchical Navigable Small World) | Multi-layer proximity graph (coarse → fine) | **State-of-art** recall/speed |
| **PQ** (Product Quantization) | Splits vectors into sub-vectors, quantizes independently | Memory compression |
| **IVF** (Inverted File Index) | K-means clustering → query nearest centroids | Backbone of FAISS |
| **Annoy** (Spotify) | Forest of random split binary trees | Read-only, fast |

### Maximum Marginal Relevance (MMR)
- After finding N most similar chunks, select K that are **both similar to query AND diverse from each other**
- Avoids returning redundant chunks from the same context
- Pick K from N in $\binom{N}{K}$ ways, scoring each combination for relevance + diversity

---

## 12. Why Naive RAG Fails

Four key failure modes:

| Failure Mode | Description |
|---|---|
| **Single-hop only** | Can't answer questions requiring synthesis across multiple chunks; no ability to follow leads |
| **Lexical gaps** | Query words may not appear verbatim in documents; synonyms not handled |
| **No re-ranking** | Top-K by cosine similarity ≠ Top-K by actual relevance |
| **No evaluation** | No measurement of context accuracy or recall before generation |

### Government Office Analogy
> *"In a government office, you go to one officer, they guide you to another. That's multi-hop. Naive RAG is like going to one person, taking whatever they say, and leaving — you won't get a complete answer."*

---

## 13. Hybrid RAG & Re-Ranking

### Hybrid Search = BM25 + Dense Retrieval

```mermaid
graph TD
    A[User Query] --> B[BM25 / Elasticsearch<br/>Lexical Search]
    A --> C[Vector DB<br/>Semantic Search]
    B --> D[Rank List 1]
    C --> E[Rank List 2]
    D --> F[Reciprocal Rank Fusion<br/>RRF]
    E --> F
    F --> G[Merged Ranked Results]
    G --> H[Cross-Encoder Re-Ranking]
    H --> I[Top-K Context → LLM]
```

### Reciprocal Rank Fusion (RRF)
- Merges two ranked lists (lexical + semantic)
- Similar to percentile-based rank fusion in JEE Mains across exam sessions
- Improves context recall by **10-30%**
- Today's **production standard** for RAG

### Two-Stage Re-Ranking
1. **Stage 1 — Bi-Encoder**: Encode query and documents independently → vector similarity → retrieve top ~100 (fast)
2. **Stage 2 — Cross-Encoder**: Encode query WITH each document (interaction) → much higher precision → pick top 5 (slower)

### Production Recommendation
- **Weaviate (W8) + Cohere Rerank** = production standard
- Pinecone + Cohere also works well
- **Don't use naive RAG** — use hybrid search + re-ranking

---

## 14. Query Rewriting & HyDE

### Query Rewriting
A powerful context retrieval mechanism where the LLM rewrites vague/incomplete user queries into more explicit, search-friendly queries.

**Example:**
- User asks: *"What is the second paper's main contribution?"*
- LLM rewrites to: *"What is the main contribution of [Actual Paper Title]?"*
- The rewritten query is used for retrieval — much better results

### HyDE (Hypothetical Document Embedding)
An advanced retrieval technique:

1. **Step-back prompting**: Rewrite query to a more abstract version
2. **Generate hypothetical answers**: LLM creates what the answer *might* look like
3. **Embed the hypothetical answers** (not the original question)
4. **Search vector DB** using hypothetical answer embeddings → find real documents with similar content
5. **Use real documents** (not hypothetical ones) for final generation

> *"The hypothetical answers sometimes contain more contextual information than your ill-formed prompt. We embed those answers and retrieve documents that contain similarities to them — but we only use the actual documents for generation."*

### Why This Works
- Hypothetical answers are in the **same semantic space** as actual document content
- Better embedding match than a short, vague query
- Bridges the gap between user's natural language and document structure

---

## 15. Key Questions from Class

1. **Q: If SFT already learns human-generated outputs, what does RLHF add?**
   A: SFT requires generating human outputs at scale (expensive). RLHF uses cheaper preference data + RL algorithms that can update weights even with noisy, sparse rewards. It's fundamentally a cost-efficiency mechanism.

2. **Q: Should we update all parameters or freeze some during SFT?**
   A: Update all parameters with a smaller learning rate. The explanation: in a small subspace around current weights, the loss landscape is approximately convex, so SGD works.

3. **Q: Is federated learning useful for RL fine-tuning?**
   A: Federated learning is a systems/engineering concern (where data is stored, how ops are performed). The core ML concepts don't change — it's implementation detail, not part of deep learning theory.

4. **Q: Which vector database should I use?**
   A: Depends on existing infrastructure and budget. If already using Redis → Redis Search. Risk-averse → Pinecone. Learning → Chroma. Production → Weaviate + Cohere. Don't overthink it — they all implement similar ANN algorithms.

5. **Q: Was early RAG necessary for simple use cases like employee onboarding chatbots?**
   A: No! Many naive RAG applications could have been replaced by a well-implemented Elasticsearch/BM25 system. Semantic search was overkill for queries like "how to apply for leave."

---

## 16. Lecture Rating

### Rating: 8.5/10

**Strengths:**
- Excellent cost-benefit analysis of SFT vs. RLHF with concrete rupee figures
- Netflix rating analogy brilliantly illustrated why preference data > absolute ratings
- Practical, opinionated advice on RAG ("naive RAG fails in the wild", "don't use these old mechanisms")
- Clear evolution narrative: Naive RAG → Hybrid RAG → Agentic RAG
- HyDE explanation was creative and well-structured

**Areas for improvement:**
- RL algorithms (PPO, GRPO) were mentioned but explicitly not covered — expected given time constraints
- Vector database comparison was rapid and may need self-study for full understanding

---

## Summary of Key Takeaways

1. **Post-training has two approaches**: SFT (expensive, label-based) and RLHF (cheaper, preference-based)
2. **Reward models** replace humans in the feedback loop; even noisy rewards work at scale
3. **Verifiable rewards** (deterministic checks) are the cheapest form of feedback for applicable tasks
4. **Context engineering** = providing the right information + instructions to the LLM
5. **RAG** retrieves relevant context from external memory; **Agents** dynamically gather context
6. **Two retrieval methods**: Sparse/lexical (BM25) and Dense/semantic (vector embeddings)
7. **Naive RAG fails** — use **Hybrid RAG** (BM25 + dense + RRF + re-ranking) in production
8. **Query rewriting** and **HyDE** dramatically improve retrieval quality
9. **Production stack**: Weaviate or Pinecone + Cohere Rerank + Hybrid Search
