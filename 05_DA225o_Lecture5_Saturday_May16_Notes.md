# DA225o Deep Learning — Lecture 5: Training Neural Networks & Gradient Descent
## Saturday, May 16, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Recap: Neural Network Abstractions](#1-recap-neural-network-abstractions)
2. [Why Classification Matters for Generative AI](#2-why-classification-matters-for-generative-ai)
3. [Representation Learning: The Core of Deep Learning](#3-representation-learning-the-core-of-deep-learning)
4. [Parameter Counting in Dense Layers](#4-parameter-counting-in-dense-layers)
5. [Loss Functions: Cross-Entropy and MSE](#5-loss-functions-cross-entropy-and-mse)
6. [Activation Functions Review](#6-activation-functions-review)
7. [Training Procedure: Iterations, Batches, Epochs](#7-training-procedure-iterations-batches-epochs)
8. [Gradient Descent: The Nandi Hills Analogy](#8-gradient-descent-the-nandi-hills-analogy)
9. [Stochastic Gradient Descent (SGD) on Non-Convex Landscapes](#9-stochastic-gradient-descent-sgd-on-non-convex-landscapes)
10. [Learning ≠ Optimization](#10-learning--optimization)
11. [Development-Testing Paradigm](#11-development-testing-paradigm)
12. [Parameters vs. Hyperparameters](#12-parameters-vs-hyperparameters)
13. [What Differentiates Frontier Models](#13-what-differentiates-frontier-models)
14. [Transfer Learning & Post-Training](#14-transfer-learning--post-training)
15. [Agentic AI Systems](#15-agentic-ai-systems)
16. [Key Questions from Class](#16-key-questions-from-class)
17. [Lecture Rating](#17-lecture-rating)

---

## 1. Recap: Neural Network Abstractions

The professor began with polls to test understanding from the previous week.

### The Three Abstractions in a Neural Network
1. **Neuron (Node)** — The fundamental learning unit
2. **Layer** — A collection of neurons
3. **Network** — A stack of layers

### Jobs of a Neuron
Every neuron has exactly **2 jobs**:
1. **Linear combination** of inputs: $z = \sum_i w_i x_i + b$ (rotation & translation of data)
2. **Non-linear activation function**: $a = \sigma(z)$

### Properties of a Neuron
- **Weights ($w$)**: Live on the connections to neurons in the upstream layer
- **Bias ($b$)**: One number per neuron
- Together, weights and biases are the **parameters** of the neuron

> **Key definition (repeated for emphasis):** *"A parameter is a property of the neuron. Parameters are weights and biases. Parameters are NOT the data."*

### Layer Types
The three most important layer types:
1. **Dense layers** (fully connected) — every neuron connected to every neuron in previous layer
2. **Convolutional layers** — not covered in this course due to time constraints
3. **Masked Multi-Head Attention layers** — the workhorse of modern AI (to be studied)

> As of 2026, most applications use only **dense + masked multi-head attention** layers.

```mermaid
graph LR
    subgraph "Neural Network Hierarchy"
        A[Parameters<br/>weights & biases] --> B[Neuron<br/>2 jobs: linear + activation]
        B --> C[Layer<br/>collection of neurons]
        C --> D[Network<br/>stack of layers]
    end
```

---

## 2. Why Classification Matters for Generative AI

**Question asked by the professor:** *"Why are we spending disproportionately high time learning about classification?"*

**Answer:** At the core of every Large Language Model (LLM), each step of autoregressive generation is a **classification problem**:
- The model predicts the next token from a vocabulary of ~200,000 tokens
- Each step = selecting one category from the vocabulary
- "IISc is located in ____" → The model must classify "Bangalore" from the entire vocabulary

> **Key insight:** Even though LLMs are "generative," every single token generation step is fundamentally a **multi-class classification** problem.

---

## 3. Representation Learning: The Core of Deep Learning

### What Layers Do Geometrically
- **Weights** perform a **rotation** of data in some high-dimensional space
- **Biases** perform a **translation** of data
- Each layer transforms the data representation to make the downstream task easier

### The Crumpled Paper Ball Analogy

> *"Imagine a crumpled ball of paper — this is your data in a complex manifold. The layers of a neural network unfold this crumpled ball into a flat sheet, where the classification task becomes trivial."*

<!-- [DIAGRAM PLACEHOLDER: Professor showed a crumpled paper ball being unfolded layer by layer, representing how neural network layers progressively simplify complex data manifolds into linearly separable representations] -->

### MNIST Example
- Input: 28 × 28 grayscale image = **784-dimensional** vector
- The network must transform this 784-dimensional complex manifold into a simple **10-dimensional** space where digits 0-9 are separable
- For GPT: Transform input token representations so the last layer can classify over ~200,000 vocabulary tokens

### Prior to Deep Learning: Feature Engineering
- **Handcrafted features**: Count horizontal lines, vertical lines, loops, curves
- Rules: "1 vertical line → digit 1", "2 loops → digit 8", "1 loop → digit 6 or 9 (then more rules needed)"
- **Support Vector Machines** (king of ML in the 1990s): Project data to higher-dimensional space where classification is easier, but too expensive → solved via dual formulation

### Deep Learning Revolution (Post-2012)
Three enablers:
1. **Data** — massive labeled datasets available
2. **GPUs** — enabled training deep stacks of neurons
3. **Gradient descent algorithm** — efficient parameter estimation

> *"The whole field of deep learning is our quest in search of ideal representations. Finding the ideal representation of data is the ultimate holy grail."*

---

## 4. Parameter Counting in Dense Layers

### Why "Dense"?
A **dense layer** connects every neuron in the current layer to **every** neuron in the upstream layer.

### Parameter Count Formula
For a dense layer with $n$ neurons connected to a previous layer with $m$ neurons:

$$\text{Parameters} = n \times m + n = n(m + 1)$$

- $n \times m$ = weights (one weight per connection)
- $n$ = biases (one per neuron)

### Worked Example (MNIST)

| Layer | Neurons | Connected To | Weights | Biases | Total Parameters |
|-------|---------|-------------|---------|--------|-----------------|
| Input (L1) | 784 | — | 0 | 0 | 0 (pass-through) |
| Hidden (L2) | 100 | 784 | 100 × 784 = 78,400 | 100 | 78,500 |
| Hidden (L3) | 50 | 100 | 50 × 100 = 5,000 | 50 | 5,050 |
| Hidden (L4) | 20 | 50 | 20 × 50 = 1,000 | 20 | 1,020 |
| Output (L5) | 10 | 20 | 10 × 20 = 200 | 10 | 210 |
| **Total** | | | | | **84,780** |

- The weight matrix of Layer 2 is a **784 × 100** matrix
- The bias vector is a **100 × 1** vector
- Operation: $\tilde{X}_2 = \sigma(W_2 \cdot \tilde{X}_1 + b_2)$ where $\tilde{X}_1$ is [N_datapoints × 784] → $\tilde{X}_2$ is [N_datapoints × 100]

> When someone says "GPT has 70 billion parameters," it means 70 billion weights and biases that must be estimated from data.

```mermaid
graph LR
    subgraph "Parameter Counting"
        A["Input Layer<br/>784 neurons<br/>0 params"] --> B["Hidden Layer 1<br/>100 neurons<br/>78,500 params"]
        B --> C["Hidden Layer 2<br/>50 neurons<br/>5,050 params"]
        C --> D["Hidden Layer 3<br/>20 neurons<br/>1,020 params"]
        D --> E["Output Layer<br/>10 neurons<br/>210 params"]
    end
```

---

## 5. Loss Functions: Cross-Entropy and MSE

### Cross-Entropy Loss (for Classification)

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log(\hat{p}_{ik})$$

Where:
- $N$ = number of data points
- $K$ = number of classes
- $y_{ik}$ = ground truth in **one-hot encoding** (1 for correct class, 0 otherwise)
- $\hat{p}_{ik}$ = predicted probability from the softmax activation

**Implementation note:** In PyTorch/TensorFlow, `categorical_cross_entropy` accepts numerals (class indices) instead of one-hot vectors — internally converts and computes log probabilities more efficiently.

### Mean Squared Error Loss (for Regression)

$$\mathcal{L}_{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

### When to Use Which

| Task | Loss Function | Output Activation |
|------|--------------|-------------------|
| Multi-class classification | Cross-Entropy | Softmax |
| Binary classification | Binary Cross-Entropy | Sigmoid |
| Regression (predict a number) | MSE | Linear |

---

## 6. Activation Functions Review

| Activation | Formula | Use Case |
|------------|---------|----------|
| **Linear** | $f(z) = z$ | No transformation |
| **ReLU** | $f(z) = \max(0, z)$ | Hidden layers (most common) |
| **Sigmoid** | $f(z) = \frac{1}{1+e^{-z}}$ | Binary classification output |
| **Softmax** | $f(z_k) = \frac{e^{z_k}}{\sum_{j} e^{z_j}}$ | Multi-class output layer |

**Log-softmax:** $\log(\text{softmax}(z_k)) = z_k - \log\left(\sum_j e^{z_j}\right)$ — used within cross-entropy computation.

**Homework:** Expand out $\log(\text{softmax})$ and verify the formula simplification.

---

## 7. Training Procedure: Iterations, Batches, Epochs

### The Training Loop

<!-- [DIAGRAM PLACEHOLDER: Professor showed the training loop diagram — Input → Forward pass through layers → Prediction (ŷ) → Loss computation against ground truth (y) → Optimizer updates weights → Repeat] -->

```mermaid
graph TD
    A[Input Data Batch] --> B[Forward Pass<br/>Through Layers]
    B --> C[Predictions ŷ]
    C --> D[Loss Function<br/>Compare ŷ vs y]
    D --> E[Optimizer<br/>Gradient Descent]
    E --> F[Update Weights<br/>& Biases]
    F --> B
    G[Ground Truth y] --> D
```

### Definitions with Example (1000 data points, batch size = 10)

| Term | Definition | Example |
|------|-----------|---------|
| **Batch** | Subset of training data used per update | 10 data points |
| **Iteration** | One forward pass + loss computation + weight update using one batch | Use 10 points, update ALL parameters once |
| **Epoch** | One complete pass through the entire training set | 100 iterations (1000 ÷ 10) |

### Critical Misconception #1: Weight Resetting
> ❌ **WRONG:** "Weights reset to random values at the start of each epoch."
> 
> ✅ **CORRECT:** Epoch 2 starts from **where Epoch 1 ended**. The model state is carried forward continuously. Weights are NEVER reset.

### Critical Misconception #2: Partial Parameter Updates
> ❌ **WRONG:** "In each iteration, only some parameters are updated (like only some data is used)."
> 
> ✅ **CORRECT:** In every single iteration, **ALL trainable parameters** across all layers are updated simultaneously.

### Shuffling Data Between Epochs
- Theoretically: Shuffle data before each epoch for better stochasticity
- **Practically:** Not necessary and can be detrimental on modern GPUs because **data movement is slow** while compute is fast. Sequential batches provide sufficient randomness.

---

## 8. Gradient Descent: The Nandi Hills Analogy

### The Story
> *"You've gone hiking at Nandi Hills (a hiking spot north of Bangalore). You parked your car in the valley. Suddenly — alien invasion! Everything goes pitch dark. No GPS, no phone, no light. But your car has a teleportation button. You need to reach the valley to press it and escape to safety."*

> *"Your sense of touch works. You can feel the ground beneath your foot."*

<!-- [DIAGRAM PLACEHOLDER: Professor showed a side-view of Nandi Hills with height contours, and a top-down contour map showing the descent path from hilltop to valley] -->

### The Algorithm
1. **Feel the ground** 360° around your foot
2. **Find the direction of steepest descent** (maximum flexion)
3. **Take one small measured step** (η — learning rate) in that direction
4. **Repeat** until your foot is completely flat (no more descent possible = converged)

### Mathematical Formulation

$$w_1^{(t+1)} = w_1^{(t)} - \eta \frac{\partial \mathcal{L}}{\partial w_1}\bigg|_{w^{(t)}}$$

$$w_2^{(t+1)} = w_2^{(t)} - \eta \frac{\partial \mathcal{L}}{\partial w_2}\bigg|_{w^{(t)}}$$

General form (vector notation):

$$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \nabla_{\mathbf{w}} \mathcal{L}\bigg|_{\mathbf{w}^{(t)}}$$

Where:
- $\eta$ = **learning rate** (the "small measured step") — an algorithmic hyperparameter
- $\nabla_{\mathbf{w}} \mathcal{L}$ = gradient of loss with respect to all parameters
- $\partial$ = partial derivative

### Key Insight: What We're Actually Moving
- We are NOT moving "down a mountain" — we are moving in **parameter space** ($w_1, w_2, \ldots$)
- The "mountain height" (loss value) is just a tool to determine direction
- We navigate a high-dimensional parameter space using loss landscape information

### Convexity Condition
> *"If the mountain (loss landscape) is convex — perfectly smooth, no boulders, no puddles, no local valleys — this procedure is GUARANTEED to reach the one true valley (global minimum)."*

**Reality:** Neural network loss landscapes are **always non-convex** → multiple local minima, saddle points, and flat regions exist.

```mermaid
graph TD
    subgraph "Gradient Descent Process"
        A["Start at random position<br/>(initial parameters)"] --> B["Compute gradient<br/>∂L/∂w at current position"]
        B --> C["Move small step η<br/>in steepest descent direction"]
        C --> D{"Gradient ≈ 0?"}
        D -->|No| B
        D -->|Yes| E["Converged<br/>(reached a minimum)"]
    end
```

---

## 9. Stochastic Gradient Descent (SGD) on Non-Convex Landscapes

### The Problem
Neural network loss landscapes are **non-convex** — they have:
- Local minima (small valleys)
- Saddle points (flat regions)
- Boulders (sudden ups and downs)

Vanilla gradient descent would get **stuck** in local minima.

### The Solution: SGD
Instead of computing the gradient on the **entire** training set, SGD computes gradients on **random batches** (subsets).

### Why SGD Escapes Local Minima (The "Changing Mountain" Analogy)

<!-- [DIAGRAM PLACEHOLDER: Professor drew two overlapping loss curves (green and blue) showing different loss surfaces for different data batches. A black dot shows the path jumping between them to avoid getting stuck in local minima] -->

> *"Every iteration, you are on a DIFFERENT mountain. On the green mountain (batch 1), you might be in a puddle (local minimum). But the next iteration, your mountain changes to the blue one (batch 2), where that puddle doesn't exist — and you can keep descending."*

**Why this works:**
- The total loss: $\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \ell_i(\theta)$
- Each batch samples a **different subset** of this sum
- Different subsets produce **different loss surfaces**
- The gradient at each iteration is a **random variable** — different estimate each time
- **On average** (in expectation), this random gradient points toward the correct direction
- The stochasticity prevents getting stuck because the gradient is **almost never exactly zero**

### Key Properties of SGD
1. **Unbiased estimator**: $\mathbb{E}[\nabla_{\text{batch}} \mathcal{L}] = \nabla_{\text{full}} \mathcal{L}$ (on average, correct direction)
2. **Noise is beneficial**: Prevents convergence to sharp local minima; finds **flatter** minima that generalize better
3. **Computational efficiency**: Don't need to process all data before each update

---

## 10. Learning ≠ Optimization

> **This was emphasized as the most important conceptual lesson of the lecture.**

### The Critical Distinction

| Aspect | Optimization | Learning |
|--------|-------------|----------|
| **Goal** | Find the global minimum of the training loss | Find parameters that ensure **generalization** on unseen data |
| **Success metric** | Training loss → 0 | Validation loss is minimized; test performance is good |
| **Desired outcome** | Reach the deepest valley | Reach a "good enough" valley where the model generalizes |

### Why Global Minima Are Bad

> *"Neural networks have the capacity to memorize ANY training data — drive training loss to exactly zero — as long as the number of parameters exceeds the number of training samples. Reaching the global minimum means the model has memorized the data. That is OVERFITTING."*

### Training vs. Validation Curves

<!-- [DIAGRAM PLACEHOLDER: Professor showed training loss (continuously decreasing, dotted line) and validation loss (decreasing then increasing, dashed line). The sweet spot where validation loss is minimized was marked as "stop here" — this is where the best model checkpoint should be saved] -->

```mermaid
graph LR
    subgraph "Loss Curves"
        direction TB
        A["Training Loss<br/>↓ Always decreases"] 
        B["Validation Loss<br/>↓ then ↑ (overfitting)"]
        C["Sweet Spot<br/>Stop training here!"]
    end
```

### The Textbook Analogy
> *"Memorizing the entire textbook = reaching the global minimum (overfitting). But can you answer out-of-distribution questions? We want you to stop studying at the point where you can generalize to unseen problems."*

### Key Quotes from the Professor
- *"We desist getting global minima. We are happy with local minima. We are not even looking for minima anymore."*
- *"Learning is done VIA optimization, but learning IS DIFFERENT from optimization."*
- *"We never use validation data to compute gradients — we only use it to decide WHEN TO STOP."*
- *"If you keep asking questions from an optimization viewpoint, you will never understand learning."*

---

## 11. Development-Testing Paradigm

### Data Split

```mermaid
graph TD
    A["Full Dataset<br/>(m rows × n columns)"] --> B["Development Set"]
    A --> C["Test Set<br/>⚠️ NEVER TOUCH<br/>during development"]
    B --> D["Training Set<br/>Used to learn parameters"]
    B --> E["Validation Set<br/>Used to tune hyperparameters"]
```

### Definitions

| Set | Purpose | Used For |
|-----|---------|----------|
| **Training Set** | Learn parameters (weights & biases) | SGD optimization |
| **Validation Set** | Tune hyperparameters, decide when to stop | Cross-validation |
| **Test Set** | Final evaluation on totally unseen data | Performance reporting |

### The Cardinal Rule

> ⚠️ **"The sanctity of the test set is paramount. We CANNOT at any cost allow test set leakage into our development process."**

### What If Test Performance Is Bad?
- ❌ **WRONG**: Tune hyperparameters using test set feedback → test set is now **contaminated**
- ✅ **CORRECT**: Go get MORE unseen data for a new test set, or increase/diversify your development set

### Why Test Set Leakage Is Fatal
> *"Many people look at test set performance, tune hyperparameters, and deploy saying 'test performance is good.' But the test set has been compromised. In weeks, the model fails in the real world. POC failures happen, AI divisions shut down, people lose jobs."*

### The Development Process
1. Split data into **development** (80%) and **test** (20%)
2. Within development: split into **train** (80%) and **validation** (20%)
3. Train model on training set, evaluate on validation set
4. Tune hyperparameters based on validation performance
5. Select best model checkpoint
6. **Only then** evaluate on test set — this is the **moment of truth**
7. If test performance matches validation → deploy
8. If not → get more diverse data and retrain (never tune on test)

---

## 12. Parameters vs. Hyperparameters

### Two Types of Hyperparameters

| Type | Examples | How Set |
|------|----------|---------|
| **Model Hyperparameters** | Depth (# layers), width (# neurons/layer), layer type, activation function | Architecture design |
| **Algorithmic Hyperparameters** | Learning rate (η), batch size, optimizer choice (SGD/Adam/RMSProp), regularization strength | Training configuration |

### Why Can't We Optimize Both Simultaneously?
> *"It is mathematically impossible to optimize parameters and hyperparameters together. It is an ill-posed problem. Hyperparameters must be TUNED; parameters must be LEARNED — as two separate steps."*

### Hyperparameter Tuning Process
1. Define a set of hyperparameter combinations to try
2. For each combination: train on training set, evaluate on validation set
3. Select the combination with the **best validation performance**
4. Use K-fold cross-validation for more robust selection
5. Hyperparameter tuning is **art, not science** — involves gut feeling and experience

---

## 13. What Differentiates Frontier Models

### All Frontier Models Share the Same Architecture
GPT-5, Claude, Gemini, Llama — all use:
- Multi-head attention + tokenization + positional embedding + dense layers + skip connections + LM head + Top-P/Top-K sampling

### The Difference Is Hyperparameters
- Data mixing order and proportions
- Embedding dimensions
- Vocabulary treatment and special character handling
- Alignment factors
- Layer normalization approaches
- Post-training recipes

> *"The hyperparameter search space is so huge that models end up being very different, even though the core principle is the same."*

### Data Is Largely the Same
- Evidence: All frontier models give identical answers to specific esoteric queries
- Suggests standardized 3rd-party data providers and RLHF data vendors
- The competitive moat is **how** data is used, not **what** data

---

## 14. Transfer Learning & Post-Training

### Historical Transfer Learning (Pre-Transformer, 2016–2020)
- Train VGGNet/ResNet on ImageNet → freeze convolutional layers → attach new classification heads → fine-tune only the heads
- Features learned from ImageNet generalized to other vision tasks

### Modern Transfer Learning (Transformer Era)
- Post-training updates **all weights** of the transformer (not just heads)
- Starting from a pre-trained checkpoint that is already in a "good region" of parameter space
- **No one trains from scratch anymore** — even frontier labs build on existing checkpoints

### Ola Krutrim Example
> *"Ola Krutrim tried to train a foundational model from scratch and failed — burned millions of rupees. Companies like OpenAI and Anthropic have a 5-year head start. Their models are already in a good state."*

---

## 15. Agentic AI Systems

### Definition
An agentic system is an AI system with **goal-directedness** that loops through:

```mermaid
graph LR
    A[Perceive<br/>Understand environment] --> B[Plan<br/>Determine steps]
    B --> C[Execute<br/>Carry out actions]
    C --> D[Evaluate<br/>Check against specs]
    D -->|Goal not met| A
    D -->|Goal met| E[Done]
```

### Example: Claude Code / Agentic Coding
| Component | Manifestation |
|-----------|--------------|
| **Goal** | Written in SPEC.md, CLAUDE.md |
| **Perceive** | grep, bash tools, reading codebase |
| **Plan** | LM determines sequence of actions |
| **Execute** | Write scripts, edit code, run tests |
| **Evaluate** | Check outputs against specifications |

### Example: Robotics
- Goal: "Fold a cloth"
- Perceive: Cameras observe the environment
- Plan: LM plans gripper movements
- Execute: Robot performs physical actions
- Evaluate: Re-perceive, check against criteria

### Poll Results (Class)
- Only 16% selected "perception" as an aspect of agentic systems (professor was disappointed — should be 100%)
- 26% had not tried specification-driven development

---

## 16. Key Questions from Class

| # | Question | Answer |
|---|----------|--------|
| 1 | What are the jobs of a neuron? | Linear combination of inputs + non-linear activation function |
| 2 | Why is classification so important? | LLM next-token prediction IS classification over the vocabulary |
| 3 | What is the "state" of a model? | Its parameters (current weights and biases) |
| 4 | How do we decide the number of layers? | Model hyperparameter — tuned via cross-validation |
| 5 | Do we reset weights between epochs? | **NO** — epoch 2 starts where epoch 1 ended |
| 6 | Are only some parameters updated per iteration? | **NO** — ALL trainable parameters are updated every iteration |
| 7 | What if test performance is bad? | Get more data or change the model — NEVER tune hyperparameters on test set |
| 8 | Can we train from scratch? | Extremely expensive and usually unnecessary — build on pre-trained checkpoints |
| 9 | What is the difference between saddle points and local minima? | SGD noise helps escape both; but in learning we don't care about finding global minima anyway |
| 10 | Can we use agentic AI to build autonomous systems? | Yes — both the tool and the product can be agentic |

---

## 17. Lecture Rating

| Criterion | Score (out of 10) | Comments |
|-----------|:-----------------:|---------|
| **Teaching Clarity** | 9/10 | Exceptionally clear explanations with strong analogies (Nandi Hills, crumpled paper, alien invasion). Professor repeated key concepts multiple times for reinforcement. |
| **Explanation Quality** | 9/10 | Deep conceptual explanations — not just formulas but geometric and intuitive understanding. The "Learning ≠ Optimization" distinction was masterfully explained. |
| **Flow of Topics** | 8.5/10 | Logical progression from recap → representation → parameters → loss → training → gradient descent → SGD → learning → development paradigm → frontier models → agentic AI. Slight tangent into Ola Krutrim and agentic AI could have been saved for later. |
| **Student Engagement** | 8/10 | Interactive polls, direct questions, chat responses. Professor actively corrected misconceptions. Good use of "repeat after me" technique. |
| **Practical Relevance** | 9/10 | Connected theory to MNIST assignment, GPT models, frontier labs, and real-world deployment. The development-testing paradigm discussion was invaluable for practitioners. |
| **Overall** | **8.7/10** | An outstanding foundational lecture that builds deep conceptual understanding. The emphasis on learning vs. optimization is a critical lesson often missed in DL courses. The Nandi Hills analogy for gradient descent is memorable and pedagogically excellent. |

---

## Key Takeaways (Professor's Summary)
1. **Parameters** are learned via SGD; **hyperparameters** are tuned manually
2. **SGD** enables effective optimization on non-convex loss landscapes through stochasticity
3. **Learning ≠ Optimization** — we want generalization, not global minima
4. **Validation loss** determines when to stop training
5. **Test set sanctity** is paramount — never use test data for development
6. **Hyperparameter tuning** is what differentiates frontier models — it's art, not science
7. **Agentic systems** = perceive → plan → execute → evaluate in a loop

---

*Notes generated from lecture transcript. Use internal knowledge to supplement where transcript was unclear.*
