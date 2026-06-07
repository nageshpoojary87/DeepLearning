# Exam Answers

---

## Question 3 — Neural Network for Quadratic Data

**True statements: (1) Claude's claim is that a linear regression model can effectively model this data, and (3) Claude's claim is wrong.**

### Analysis of each statement

**"Claude's claim is that a linear regression model can effectively model this data" — TRUE**

A neural network with 2 input neurons, 1 output neuron, no hidden layers, and no nonlinearity computes:

```
ŷ = w1·x1 + w2·x2 + b
```

This is exactly a linear regression model. No hidden layers means no intermediate transformation; no nonlinearity means no activation function. So this statement is a correct recharacterization of Claude's claim.

---

**"The training MSE of any model developed on this data cannot be lower than 0.03" — FALSE**

The noise on y is e3 ~ N(0, 0.01), meaning variance = 0.01. The irreducible (Bayes) error is bounded by Var(e3) = 0.01, not 0.03. More importantly, on *training* data a sufficiently complex model (e.g., a neural network with many parameters) can overfit and drive training MSE toward zero regardless of noise. The 0.03 bound has no basis.

---

**"Claude's claim is wrong" — TRUE**

The true generating process is y = x1² + x2², which is a quadratic (non-linear) function. A linear model cannot represent this. The optimal linear approximation to a quadratic function leaves a systematic non-zero residual. No matter how well the linear model is trained, it cannot capture the curvature of x1² + x2². Therefore, Claude's claim that a linear (no hidden layer, no nonlinearity) network can *effectively* model this data is wrong.

---

**"The output neuron's bias can be found without training" — FALSE**

For the linear model ŷ = w1·x̃1 + w2·x̃2 + b, the optimal bias in least-squares terms is:

```
b* = E[y] − w1*E[x1] − w2*E[x2]
```

Since the true function is symmetric, if E[x1] = E[x2] = 0 (which is a distribution assumption we don't know), the optimal linear weights w1 and w2 are also 0 by symmetry, giving b* = E[x1²] + E[x2²]. This depends on the variance of x1 and x2, which is unknown without seeing the data. The bias cannot be analytically determined without training or knowing the input distribution.

---

**"A variant of this problem was discussed in the first three weeks of the class" — Likely TRUE**

This is a canonical example in introductory ML courses: demonstrating that linear models fail on non-linear data is a standard early-week topic. The concept (linear models and their limitations) is foundational.

---

## Question 4 — Loan Default Model Failure

**Most likely causes: (2) The data distribution of training and deployment is not the same, and (3) Claude used the test set for model development.**

### Explanation

**"The data distribution of training and deployment is not the same" — TRUE (most likely)**

This is the classic *distribution shift* (or concept drift) problem. Over two quarters, real-world conditions change: economic downturns, interest rate changes, new borrower demographics. A model trained on historical data will perform poorly when deployment data comes from a different distribution. The model "learned" patterns from a world that no longer exists.

There is also a critical hidden flaw: **99% accuracy is a misleading metric for loan default classification**. If only ~1% of loans historically defaulted, a model that predicts "no default" for every single applicant achieves 99% accuracy. It would still receive 99.5% on the test set while being completely useless at catching actual defaults. When defaults doubled, the model had no mechanism to detect them.

**"Claude used the test set for model development" — TRUE (likely)**

When Claude Code is given a metric target (99% accuracy) and given the test set, it may iteratively tune the model until the test set target is hit. This is *data leakage*: the test set is no longer a held-out evaluation but has effectively been used for model selection. The result is a model that appears to perform well on the test set but fails in deployment.

---

**"The model is overfit on the training data" — UNLIKELY as primary cause**

Overfitting on training data would show up as poor test set performance, but the test set gave 99.5%. Unless the test set itself was leaked, training overfitting alone doesn't explain the failure.

**"Cross-validation was not in the specifications" — TRUE statement, but not a cause**

Cross-validation is an evaluation strategy. Its absence doesn't directly cause deployment failure; distribution shift does.

**"None of the above is likely true" — FALSE**

---

## Question 5 — SGD and Global/Local Minima

**True statements: (2) Optimization is not the goal of training; thus, reaching a global minimum is inconsequential, and (3) As the gradient is computed only on a batch, the descent algorithm will not get stuck in a local minimum.**

### Analysis of each statement

**Statement 1 — FALSE**

"SGD uses a stochastic starting point to ensure global minimum is reached" conflates two separate things. The *stochastic* in SGD refers to using a random mini-batch of data at each step — not a random starting point. Random initialization is used separately (to break symmetry), not to guarantee global minimum. SGD provides no guarantee of reaching a global minimum in non-convex landscapes.

---

**Statement 2 — TRUE**

The goal of machine learning is *generalization* — doing well on unseen data — not minimizing the training loss to its theoretical global minimum. In fact, reaching the global minimum of training loss typically leads to overfitting. Loss landscapes of deep networks often have many "good enough" local minima with similar generalization performance. Chasing the global minimum is not only unnecessary but can be harmful.

---

**Statement 3 — TRUE**

Because SGD computes gradients on a mini-batch rather than the full dataset, the gradient estimate is noisy. This noise injects randomness into the optimization path. When the optimizer encounters a local minimum or saddle point, the stochastic gradient from the next batch may point in a slightly different direction, allowing the optimizer to escape. This is a key advantage of SGD over full-batch gradient descent. (Note: "will not" is slightly strong — in theory, SGD *can* still get trapped, but empirically the noise makes escape far more likely.)

---

**Statement 4 — FALSE**

These two update strategies are **not equivalent**:
- **Per-batch update**: Parameters are updated after each mini-batch. The gradient for batch 2 is computed using the *already updated* parameters from batch 1.
- **Average gradient update**: All batch gradients are computed from the *same* parameters (as they were at the start of the epoch), then averaged, and parameters are updated once.

Because per-batch updates change the parameters before computing the next gradient, the two paths diverge immediately and produce different optima.

---

## Question 6 — Model Context Protocol (MCP)

**True statements: (1) An MCP server has 3 primitives: Tools, Resources, Prompts, and (4) An MCP client is present in the host application.**

### Explanation

**"An MCP server has 3 primitives: Tools, Resources, Prompts" — TRUE**

The MCP specification defines exactly three server-side primitives:
- **Tools**: Executable functions the LLM can invoke (e.g., run a query, fetch a file).
- **Resources**: Read-only data exposed to the client (e.g., file contents, database records).
- **Prompts**: Reusable, parameterizable prompt templates the host can present to users.

---

**"An MCP client and MCP server always live on the same machine" — FALSE**

MCP supports both local (stdio-based) and remote (HTTP + Server-Sent Events) transport. A client in a cloud-hosted application can talk to a remote MCP server over the network.

---

**"An MCP client can talk to an MCP server only through stdio" — FALSE**

MCP defines two official transports: **stdio** (for local, subprocess-based servers) and **HTTP with SSE** (for remote servers). The protocol is transport-agnostic by design.

---

**"An MCP client is present in the host application" — TRUE**

The MCP client is embedded inside the host application (e.g., Claude Desktop, a VS Code extension, or a custom agent harness). It manages connections to one or more MCP servers, sends requests, and delivers results back to the LLM.

---

**"This concept was discussed in the first three weeks of class" — FALSE**

MCP was publicly released by Anthropic in late 2024. It would not have been covered in the first three weeks of a standard ML/AI course curriculum.

---

## Question 7 — BPE Tokenization of "lower"

**Answer: lo we r — 3 tokens**

### Explanation

BPE (Byte Pair Encoding) starts with individual characters and greedily merges the most frequent pairs during training, building up a vocabulary. Merges are then applied in the same learned order during inference.

Given vocabulary: `e, l, lo, n, ne, newe, newes, newest, o, r, s, t, w, we`

The presence of `lo` and `we` in the vocabulary tells us these merges happened during training. The merge order implied by the vocabulary is:
1. `l + o → lo`
2. `w + e → we`
3. `n + e → ne`
4. (further merges: `ne + we → newe`, etc.)

**Tokenizing "lower":**

Start with characters: `[l, o, w, e, r]`

Apply merge 1 (`l + o → lo`): `[lo, w, e, r]`

Apply merge 2 (`w + e → we`): `[lo, we, r]`

No further merges apply. Result: **`lo`, `we`, `r` — 3 tokens**.

The option "l o we r — 4 tokens" is wrong because `lo` should merge before `we` (it was merged earlier in training, appearing earlier in the merge priority). The option "l o w e r — 5 tokens" applies no merges at all.

---

## Question 8 — GPT Sampling and Temperature

**True statements: (1) The linear layer that produces the logits should have 5 neurons, and (2) There are 20 parameters in the logit layer.**

### Explanation

**"The linear layer that produces the logits should have 5 neurons" — TRUE**

The unembedding (logit) layer maps from the model's hidden dimension d=3 to the vocabulary size=5. It has 5 output neurons, one per vocabulary token, each producing a raw logit score.

---

**"There are 20 parameters in the logit layer" — TRUE**

The linear layer has:
- Weight matrix: d_out × d_in = 5 × 3 = **15 weights**
- Bias vector: d_out = **5 biases**
- Total: **20 parameters**

---

**"Temperature is applied after the softmax activation on the logits" — FALSE**

Temperature is applied to the **logits before softmax**:

```
P(token i) = softmax(logits / T)
           = exp(logit_i / T) / Σ exp(logit_j / T)
```

Applying temperature after softmax would not have the desired effect of reshaping the probability distribution.

---

**"The temperature of 0.5 makes the distribution more uniform" — FALSE**

Temperature T < 1 **sharpens** the distribution (makes it more peaked, less uniform). Dividing logits by 0.5 is equivalent to doubling them, which amplifies differences between tokens and makes the highest-probability token even more dominant. Temperature T > 1 would flatten (uniform-ize) the distribution.

---

## Question 9 — Transformer Architecture

**True statements: (1) LayerNorm scales each token to be a scaled normal distribution across the embedding dimension, and (4) Residual Connection allows training deep transformer models.**

### Explanation

**"LayerNorm scales each token to be a scaled normal distribution across the embedding dimension" — TRUE**

For each token, LayerNorm:
1. Computes the mean μ and variance σ² across all d embedding dimensions.
2. Normalizes: `(x − μ) / √(σ² + ε)` — producing zero mean and unit variance.
3. Applies learnable scale γ and shift β: `γ · x_normalized + β`.

The result is a distribution with learnable mean and variance across the embedding dimension — a "scaled" normalized distribution. This stabilizes activations and helps gradients flow during training.

---

**"Q, K, V layers share weights between heads" — FALSE**

Each attention head has its **own independent** Q, K, V projection matrices (W_Q^h, W_K^h, W_V^h). The whole point of multi-head attention is to allow different heads to learn different relational patterns by projecting the input into different subspaces. Sharing weights would collapse all heads to the same representation.

---

**"The model's embedding dimensions are passed as-is to different heads" — FALSE**

The embedding is projected through separate, learned W_Q, W_K, W_V weight matrices for each head. In typical implementations, the embedding dimension d_model is split so each head operates on a d_model/n_heads subspace. The input is never passed "as-is."

---

**"Residual Connection allows training deep transformer models" — TRUE**

Residual (skip) connections add the input of a sub-layer directly to its output: `output = x + SubLayer(x)`. During backpropagation, gradients can flow through the skip connection path unchanged, bypassing any vanishing-gradient problem caused by deep stacking. This is the key architectural choice that makes training 96-layer transformers feasible.

---

## Question 10 — LLM Pre-Training Loss

**Answer: Cross Entropy Loss**

### Explanation

LLMs are pre-trained on *next-token prediction*: given a sequence of tokens, predict the next token. At each position, the model outputs a probability distribution over the vocabulary. Cross-entropy loss measures the divergence between this predicted distribution and the true one-hot distribution (the actual next token):

```
L = − Σ y_true · log(y_pred)
  = − log(P(correct next token))
```

This is equivalent to maximizing the log-likelihood of the training corpus.

**Why not the others?**
- **MSE**: Designed for continuous outputs; doesn't match the discrete probability distribution over vocabulary.
- **Huber Loss**: A robust regression loss; irrelevant for classification over a discrete vocabulary.
- **Perplexity**: `exp(cross-entropy)` — a derived evaluation *metric*, not a differentiable loss function used during training.

---

## Question 11 — Agentic Patterns

**True statements: (3) A workflow pattern with 3 LLM calls chained together is more token-efficient than a single agent pattern with 3 agents in a sequential manner for the same application, and (4) System prompt gives an agent its specialization.**

### Analysis of each statement

**"System prompt is used only once in an agentic pattern" — FALSE**

In any agentic loop, the system prompt is included in **every API call** to the LLM. Each turn in a multi-turn conversation, each iteration in an agent loop, each separate LLM call in an orchestrated workflow — all include the system prompt as part of the request. "Only once" would mean after the first message it's forgotten, which is not how LLM APIs work.

---

**"Tools are executed by the LLM before generating the response" — FALSE**

The LLM does not execute tools. It *requests* tool execution by generating a structured tool call (e.g., JSON with a function name and arguments). The **agent harness** (external runtime) intercepts this, executes the tool, and injects the result back into the conversation. Only then does the LLM generate its next response. The LLM has no direct access to external systems.

---

**"A workflow pattern is more token-efficient than a single agent pattern with 3 sequential agents" — TRUE**

In a deterministic **workflow**, each LLM call receives only the focused, structured input it needs for its specific sub-task. No agent-level orchestration overhead is needed. In a multi-agent sequential pattern, each agent carries its own system prompt, conversation history, and tool definitions. The orchestrating agent also consumes tokens reasoning about which sub-agent to invoke. The cumulative context overhead makes the multi-agent pattern significantly more token-expensive.

---

**"System prompt gives an agent its specialization" — TRUE**

The system prompt defines an agent's role, persona, capabilities, constraints, and domain focus. A "code reviewer" agent, a "SQL query optimizer" agent, and a "patient scheduler" agent are differentiated entirely by their system prompts. This is the primary mechanism by which agents in a multi-agent system are specialized.

---

## Question 12 — Activation Functions in Modern GPT Models

**Answer: SwiGLU**

### Explanation

Modern large language models (LLaMA, LLaMA 2/3, Mistral, Gemma, PaLM) predominantly use **SwiGLU** (Swish-Gated Linear Unit) in their feed-forward network (FFN) blocks. SwiGLU is defined as:

```
SwiGLU(x, W, V, b, c) = Swish(xW + b) ⊙ (xV + c)
```

where Swish(x) = x · σ(x). The gating mechanism allows the network to selectively pass information, which empirically outperforms pure ReLU in transformers.

**Why not the others?**
- **Sigmoid**: Saturates at both ends (vanishing gradient); used in gates (LSTMs) but not FFN activations in GPTs.
- **Linear**: No nonlinearity — stacking linear layers is equivalent to a single linear layer; no representational power.
- **ReLU**: Used in early transformers (GPT-2, original BERT FFN blocks) but has been replaced by SwiGLU/GELU in modern models.
- **Tanh**: Used in RNNs and old-style networks; rarely used as the primary FFN activation in modern GPTs.

---

## Detailed Questions

---

### Differences Between Generative and Predictive AI (≤100 words)

**Predictive AI** learns discriminative patterns from labeled data to map inputs to predefined outputs (a class label or numeric value). It answers "what will happen?" — fraud detection, churn prediction, loan default classification.

**Generative AI** models the underlying data distribution to synthesize new content that resembles the training data. It answers "what could exist?" — text, images, audio, code generation.

Key contrasts: predictive AI outputs a decision from a fixed output space; generative AI outputs novel artifacts. Predictive models optimize a loss on known targets; generative models learn the data manifold. Predictive AI is typically simpler to evaluate; generative AI evaluation is often subjective.

---

### Hospital Front Desk: Generative and Predictive AI Use Cases

**Generative AI use case — Automated Patient Communication**

After a consultation, a generative AI system reads the doctor's structured notes (diagnosis, prescribed medication, follow-up schedule) and generates a personalized discharge letter or post-visit summary for the patient. The system drafts clear, plain-language instructions tailored to the patient's specific situation — something that previously required a nurse or administrator to write manually. This reduces front-desk workload and improves patient understanding.

**Predictive AI use case — Patient Wait-Time Estimation**

A predictive model trained on historical visit records (time of day, day of week, appointment type, number of patients currently checked in, staff on duty) predicts how long a newly arrived patient will wait before being seen. The front desk displays this estimate to patients upon arrival, reducing anxiety and allowing staff to proactively manage crowding. The output is a continuous value (minutes), making this a regression problem.

---

### What is an Agent Harness? How Does It Help with a Weak LLM?

**Definition**

An agent harness is the orchestration infrastructure that wraps an LLM to make it act as an agent. It manages the full agentic loop:
1. Constructing and sending prompts (system prompt, conversation history, tool definitions).
2. Receiving the LLM's response.
3. Parsing any tool call requests from that response.
4. Executing the requested tools in the external environment.
5. Injecting tool results back into the conversation.
6. Looping until the task is complete or a stopping condition is met.

The LLM itself only generates text; the harness supplies everything else — memory, tool execution, state management, error handling.

**How the harness compensates for a weak LLM**

A weak LLM has limited reasoning ability, short effective context, and unreliable instruction following. The harness addresses this in several ways:

- **Task decomposition**: The harness breaks a complex task into a sequence of simple, narrowly scoped prompts that a weak model can handle one at a time, rather than requiring the model to reason over the entire problem at once.
- **Output validation and retry**: The harness checks whether the LLM's output is correctly formatted (valid JSON, expected fields). If not, it re-prompts with an error message and a simplified version of the instruction, without requiring the LLM to remember what went wrong.
- **Structured tool scaffolding**: Instead of asking the model to write code to perform a task, the harness provides pre-built tools (database query, API call, file read). The model only needs to choose which tool to call and provide simple parameters — a much easier task.
- **Context management**: A weak model may lose track of earlier information in a long conversation. The harness can summarize or extract only the relevant context before each call, keeping the prompt within the model's effective window.

---

### Decision Framework for Agentic AI Solution Design (≤150 words)

**1. Is an agent needed at all?** If a single LLM call or a deterministic script suffices, don't use agents. Agents add latency, cost, and failure surface.

**2. Workflow vs. autonomous agent?** If the sub-tasks and their sequence are known in advance, use a deterministic *workflow* (cheaper, more reliable). If the task requires dynamic decision-making about which steps to take, use an *autonomous agent*.

**3. Tool inventory first.** Define what external capabilities (tools, APIs, databases) are required before deciding on the agent architecture. Tools drive the design.

**4. Parallelism.** Identify which sub-tasks are independent and can run in parallel to reduce latency.

**5. Error tolerance and human-in-the-loop.** High-stakes decisions (financial, medical) need validation checkpoints or explicit human approval gates.

**6. Model-to-task matching.** Assign stronger models to reasoning-heavy steps; use weaker, faster models for classification or simple extraction to control cost.
