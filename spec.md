This is the exam question. Answer all those questions in detail and explain the concepts also along with the answers in seperate .md file


3.Assume that a real data-generating process is of the form y=x1^2+x2^2. You are given 100 rows of (x1+e1, x2+e2, y+e3) data, where e1, e2 and e3 are normal random variable N(0,0.01). Claude claims that a simple neural network with an input layer with 2 neurons and an output layer with 1 neuron, with no hidden layers and nonlinearity, can effectively model this data. Analyse the following statements and identify all that are TRUE.


Claude’s claim is that a linear regression model can effectively model this data
The training MSE of any model developed on this data cannot be lower than 0.03
Claude’s claim is wrong
The output neuron’s bias of the model Claude has proposed can be found without training
A variant of this problem was discussed in the 1st three weeks of the class


4.A stakeholder wants 99% accuracy for a loan default classification problem. So, you add this want as a requirement to your SPEC.md file and proceed to develop a model using Claude Code. On the test set, you find that the model is indeed giving 99.5% accuracy. So you go ahead and deploy the model. However, after two quarters, the stakeholder returns to say that loan defaults have doubled over the last 6 months. Identify the most likely causes.

The model is overfit on the training data.
The data distribution of training and deployment is not the same
Claude used the test set for model development
Cross-validation was not in the specifications
None of the above is likely true


5. One of the most common questions in learning stochastic gradient descent is about global and local minima. Which of the following statements is/are TRUE in this context?

Learning is a non-convex optimization; thus, stochastic gradient descent uses a stochastic starting point to ensure that during training, the global minimum is reached.
Optimization is not the goal of training; thus, reaching a global minimum is inconsequential.
As the gradient is computed only on a batch, the descent algorithm will not get stuck in a local minimum
In an epoch, updating the parameters using the gradient in every batch and updating the parameters using an average of the gradients across every batch are equivalent.
This concept was not discussed in the class.



6.Which of the following is/are TRUE with respect to Model Context Protocol (MCP)?

An MCP server has 3 primitives: Tools, Resources, Prompts
An MCP client and MCP server always live on the same machine
An MCP client can talk to an MCP server only through stdio
An MCP client is present in the host application
This concept was discussed in the first three weeks of class


7.Tokenization question. The following vocabulary was formed after byte pair encoding (BPE): e, l, lo, n, ne, newe, newes, newest, o, r, s, t, w, we
 Pick which tokens are formed from the new word “lower”

l o w e r – 5 tokens
lo we r – 3 tokens
l o we r – 4 tokens
Tokenization cannot be determined with the provided information in the question


8.Sampling question. The internal representation of last token of the last transformer block of a custom GPT model is a d=3 vector [0.1, 0.2, 0.3]. The vocabulary size of our model is 5. Temperature of 0.5 is used. Which of the following is/are TRUE?

The linear layer that produces the logits should have 5 neurons
There are 20 parameters in the logit layer
Temperature is applied after the softmax activation on the logits
The temperature used here makes the distribution over token more uniform
This topic was not discussed in the class


9.Which of the following about a transformer architecture is/are TRUE?

LayerNorm scales each token to be a scaled normal distribution across the embedding dimension
The dense layers corresponding to Q,K,V have the same weights (they are shared) between different heads in one multi-head attention block
The model’s embedding dimensions are passed as is to the different heads on a multi-headed attention block
Residual Connection allows training deep transformer models
None of the above is TRUE


10.Pre-training goal question. What is the loss function used during pre-training of LLMs?

Cross Entropy Loss
Mean Squared Error Loss
Huber Loss
Perplexity Loss
None of the above

11.Which of the following is/are TRUE about agentic patterns?

System prompt is used only once in an agentic pattern
Tools are executed by the LLM before generating the response
A workflow pattern with 3 LLM calls chained together is more token-efficient than a single agent pattern with 3 agents in a sequential manner for the same application
System prompt gives an agent its specialization
None of the above is TRUE

12.What is/are the most common activation function(s) used in modern GPT models?


Sigmoid
Linear
ReLU
SwiGLU
Tanh

Detailed Questions
Write the main differences between Generative and Predictive AI (Max – 100 words)
In a hospital front desk, identify and explain one generative AI and one predictive AI use case. 
What is an agent harness? Explain how harness can help when using a weak LLM 
What is the decision framework that you will use for agentic AI solution design? (Max – 150 words)

