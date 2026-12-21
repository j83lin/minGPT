
# minGPT

![mingpt](mingpt.jpg)

A PyTorch re-implementation of [GPT](https://github.com/openai/gpt-2), both training and inference. minGPT tries to be small, clean, interpretable and educational, as most of the currently available GPT model implementations can a bit sprawling. GPT is not a complicated model and this implementation is appropriately about 300 lines of code (see [mingpt/model.py](mingpt/model.py)). All that's going on is that a sequence of indices feeds into a [Transformer](https://arxiv.org/abs/1706.03762), and a probability distribution over the next index in the sequence comes out. The majority of the complexity is just being clever with batching (both across examples and over sequence length) for efficiency.

**note (Jan 2023)**: though I may continue to accept and change some details, minGPT is in a semi-archived state. For more recent developments see my rewrite [nanoGPT](https://github.com/karpathy/nanoGPT). Basically, minGPT became referenced across a wide variety of places (notebooks, blogs, courses, books, etc.) which made me less willing to make the bigger changes I wanted to make to move the code forward. I also wanted to change the direction a bit, from a sole focus on education to something that is still simple and hackable but has teeth (reproduces medium-sized industry benchmarks, accepts some tradeoffs to gain runtime efficiency, etc).

The minGPT library is three files: [mingpt/model.py](mingpt/model.py) contains the actual Transformer model definition, [mingpt/bpe.py](mingpt/bpe.py) contains a mildly refactored Byte Pair Encoder that translates between text and sequences of integers exactly like OpenAI did in GPT, [mingpt/trainer.py](mingpt/trainer.py) is (GPT-independent) PyTorch boilerplate code that trains the model. Then there are a number of demos and projects that use the library in the `projects` folder:

- `projects/adder` trains a GPT from scratch to add numbers (inspired by the addition section in the GPT-3 paper)
- `projects/chargpt` trains a GPT to be a character-level language model on some input text file
- `demo.ipynb` shows a minimal usage of the `GPT` and `Trainer` in a notebook format on a simple sorting example
- `generate.ipynb` shows how one can load a pretrained GPT2 and generate text given some prompt

### Library Installation

If you want to `import mingpt` into your project:

```
git clone https://github.com/karpathy/minGPT.git
cd minGPT
pip install -e .
```

### Usage

Here's how you'd instantiate a GPT-2 (124M param version):

```python
from mingpt.model import GPT
model_config = GPT.get_default_config()
model_config.model_type = 'gpt2'
model_config.vocab_size = 50257 # openai's model vocabulary
model_config.block_size = 1024  # openai's model block_size (i.e. input context length)
model = GPT(model_config)
```

And here's how you'd train it:

```python
# your subclass of torch.utils.data.Dataset that emits example
# torch LongTensor of lengths up to 1024, with integers from [0,50257)
train_dataset = YourDataset()

from mingpt.trainer import Trainer
train_config = Trainer.get_default_config()
train_config.learning_rate = 5e-4 # many possible options, see the file
train_config.max_iters = 1000
train_config.batch_size = 32
trainer = Trainer(train_config, model, train_dataset)
trainer.run()
```

See `demo.ipynb` for a more concrete example.

### Unit tests

Coverage is not super amazing just yet but:

```
python -m unittest discover tests
```

### todos

- add gpt-2 finetuning demo on arbitrary given text file
- add dialog agent demo
- better docs of outcomes for existing projects (adder, chargpt)
- add mixed precision and related training scaling goodies
- distributed training support
- reproduce some benchmarks in projects/, e.g. text8 or other language modeling
- proper logging instead of print statement amateur hour haha
- i probably should have a requirements.txt file...
- it should be possible to load in many other model weights other than just gpt2-\*

### References

Code:

- [openai/gpt-2](https://github.com/openai/gpt-2) has the model definition in TensorFlow, but not the training code
- [openai/image-gpt](https://github.com/openai/image-gpt) has some more modern gpt-3 like modification in its code, good reference as well
- [huggingface/transformers](https://github.com/huggingface/transformers) has a [language-modeling example](https://github.com/huggingface/transformers/tree/master/examples/pytorch/language-modeling). It is full-featured but as a result also somewhat challenging to trace. E.g. some large functions have as much as 90% unused code behind various branching statements that is unused in the default setting of simple language modeling

Papers + some implementation notes:

#### Improving Language Understanding by Generative Pre-Training (GPT-1)

- Our model largely follows the original transformer work
- We trained a 12-layer decoder-only transformer with masked self-attention heads (768 dimensional states and 12 attention heads). For the position-wise feed-forward networks, we used 3072 dimensional inner states.
- Adam max learning rate of 2.5e-4. (later GPT-3 for this model size uses 6e-4)
- LR decay: increased linearly from zero over the first 2000 updates and annealed to 0 using a cosine schedule
- We train for 100 epochs on minibatches of 64 randomly sampled, contiguous sequences of 512 tokens.
- Since layernorm is used extensively throughout the model, a simple weight initialization of N(0, 0.02) was sufficient
- bytepair encoding (BPE) vocabulary with 40,000 merges
- residual, embedding, and attention dropouts with a rate of 0.1 for regularization.
- modified version of L2 regularization proposed in (37), with w = 0.01 on all non bias or gain weights
- For the activation function, we used the Gaussian Error Linear Unit (GELU).
- We used learned position embeddings instead of the sinusoidal version proposed in the original work
- For finetuning: We add dropout to the classifier with a rate of 0.1. learning rate of 6.25e-5 and a batchsize of 32. 3 epochs. We use a linear learning rate decay schedule with warmup over 0.2% of training. λ was set to 0.5.
- GPT-1 model is 12 layers and d_model 768, ~117M params

#### Language Models are Unsupervised Multitask Learners (GPT-2)

- LayerNorm was moved to the input of each sub-block, similar to a pre-activation residual network
- an additional layer normalization was added after the final self-attention block.
- modified initialization which accounts for the accumulation on the residual path with model depth is used. We scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of residual layers. (weird because in their released code i can only find a simple use of the old 0.02... in their release of image-gpt I found it used for c_proj, and even then only for attn, not for mlp. huh. https://github.com/openai/image-gpt/blob/master/src/model.py)
- the vocabulary is expanded to 50,257
- increase the context size from 512 to 1024 tokens
- larger batchsize of 512 is used
- GPT-2 used 48 layers and d_model 1600 (vs. original 12 layers and d_model 768). ~1.542B params

#### Language Models are Few-Shot Learners (GPT-3)

- GPT-3: 96 layers, 96 heads, with d_model of 12,288 (175B parameters).
- GPT-1-like: 12 layers, 12 heads, d_model 768 (125M)
- We use the same model and architecture as GPT-2, including the modified initialization, pre-normalization, and reversible tokenization described therein
- we use alternating dense and locally banded sparse attention patterns in the layers of the transformer, similar to the Sparse Transformer
- we always have the feedforward layer four times the size of the bottleneck layer, dff = 4 ∗ dmodel
- all models use a context window of nctx = 2048 tokens.
- Adam with β1 = 0.9, β2 = 0.95, and eps = 10−8
- All models use weight decay of 0.1 to provide a small amount of regularization. (NOTE: GPT-1 used 0.01 I believe, see above)
- clip the global norm of the gradient at 1.0
- Linear LR warmup over the first 375 million tokens. Then use cosine decay for learning rate down to 10% of its value, over 260 billion tokens.
- gradually increase the batch size linearly from a small value (32k tokens) to the full value over the first 4-12 billion tokens of training, depending on the model size.
- full 2048-sized time context window is always used, with a special END OF DOCUMENT token delimiter

#### Generative Pretraining from Pixels (Image GPT)

- When working with images, we pick the identity permutation πi = i for 1 ≤ i ≤ n, also known as raster order.
- we create our own 9-bit color palette by clustering (R, G, B) pixel values using k-means with k = 512.
- Our largest model, iGPT-XL, contains L = 60 layers and uses an embedding size of d = 3072 for a total of 6.8B parameters.
- Our next largest model, iGPT-L, is essentially identical to GPT-2 with L = 48 layers, but contains a slightly smaller embedding size of d = 1536 (vs 1600) for a total of 1.4B parameters.
- We use the same model code as GPT-2, except that we initialize weights in the layerdependent fashion as in Sparse Transformer (Child et al., 2019) and zero-initialize all projections producing logits.
- We also train iGPT-M, a 455M parameter model with L = 36 and d = 1024
- iGPT-S, a 76M parameter model with L = 24 and d = 512 (okay, and how many heads? looks like the Github code claims 8)
- When pre-training iGPT-XL, we use a batch size of 64 and train for 2M iterations, and for all other models we use a batch size of 128 and train for 1M iterations.
- Adam with β1 = 0.9 and β2 = 0.95
- The learning rate is warmed up for one epoch, and then decays to 0
- We did not use weight decay because applying a small weight decay of 0.01 did not change representation quality.
- iGPT-S lr 0.003
- No dropout is used.

### Theoretical Foundations & Equations

`minGPT` implements the GPT-1 / GPT-2 decoder-only Transformer (`mingpt/model.py`) paired with a generic PyTorch training loop (`mingpt/trainer.py`).

#### Notation (with `gpt2` / `gpt-mini` examples)
| Symbol | Meaning | Example in `mingpt/model.py` |
| :--- | :--- | :--- |
| $`B`$ | Batch size | `batch_size = 32` (in `Trainer`) |
| $`T`$ | Sequence length ($`\le T_{\max}`$, `block_size`) | `block_size = 1024` for `gpt2` |
| $`C`$ (`n_embd`) | Residual stream / embedding dimension | `768` for `gpt2`, `192` for `gpt-mini` |
| $`H`$ (`n_head`), $`d_h`$ | Number of attention heads & head dimension ($`d_h = C/H`$) | `12` heads ($`d_h = 64`$) for `gpt2` |
| $`N`$ (`n_layer`) | Number of Transformer `Block` layers | `12` for `gpt2`, `6` for `gpt-mini` |
| $`\lvert V \rvert`$ (`vocab_size`) | BPE or character vocabulary size | `50257` for `gpt2` (`mingpt/bpe.py`) |

#### 1. Input Representation (`GPT.forward`)
Given integer token indices `idx` of shape `(B, T)`, `GPT` looks up token embeddings `wte` and learned positional embeddings `wpe` for positions `pos = [0, 1, ..., T-1]`, sums them, and applies embedding dropout:

```math
X^{(0)} = \text{Dropout}\big(E_{\text{tok}}[\text{idx}] + E_{\text{pos}}[0:T]\big) \in \mathbb{R}^{B \times T \times C}
```

**Example (`projects/adder`):** A 2-digit addition `85 + 50 = 135` is encoded as digit tokens `[8, 5, 5, 0, 1, 3, 5]`. With `wte[8] = [0.5, -0.3]` and `wpe[0] = [0.1, 0.2]`, the first input vector is $`X^{(0)}_{0,0} = [0.6, -0.1]`$.

#### 2. Batched Causal Multi-Head Self-Attention (`CausalSelfAttention`)
Rather than creating separate `nn.Linear` layers per head, `c_attn` projects $`X \in \mathbb{R}^{B \times T \times C}`$ into $`3C`$ channels in one matrix multiply and splits into $`Q, K, V`$, reshaping each to `(B, H, T, d_h)`:

```math
[Q, K, V] = X W_{\text{attn}} + b_{\text{attn}}, \qquad Q, K, V \in \mathbb{R}^{B \times H \times T \times d_h}
```

Scaled dot-product attention computes pairwise token affinities, applies the lower-triangular causal mask `self.bias` so position $`i`$ can only attend to $`j \le i`$, normalizes with softmax, applies attention dropout, and weights $`V`$:

```math
\text{Attn}(Q, K, V) = \text{Dropout}\left(\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right)\right) V, \qquad M_{ij} = \begin{cases} 0 & i \ge j \\ -\infty & i \lt j \end{cases}
```

The $`H`$ heads are transposed and concatenated back to `(B, T, C)`, then projected through `c_proj` with residual dropout.

**Example ($`T = 2`$, $`d_h = 2`$):** Given

```math
Q = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 1.0 \end{bmatrix}, \quad K = \begin{bmatrix} 1.0 & 0.5 \\ 0.0 & 1.0 \end{bmatrix}, \quad V = \begin{bmatrix} 0.2 & 0.8 \\ 0.6 & 0.4 \end{bmatrix}
```

```math
\frac{QK^\top}{\sqrt{2}} + M \approx \begin{bmatrix} 0.707 & -\infty \\ 0.707 & 0.707 \end{bmatrix} \xrightarrow{\text{row softmax}} A = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 0.5 \end{bmatrix} \implies A V = \begin{bmatrix} 0.2 & 0.8 \\ 0.4 & 0.6 \end{bmatrix}
```

#### 3. Pre-LN Block & `NewGELU` Feed-Forward Network (`Block`)
Following GPT-2, LayerNorm is applied *before* each sub-layer (`ln_1`, `ln_2`), and the MLP expands $`C \to 4C \to C`$ (e.g., $`768 \to 3072 \to 768`$ for `gpt2`) using OpenAI/BERT's tanh-approximated GELU:

```math
\text{GELU}(u) \approx 0.5 u \left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}\left(u + 0.044715 u^3\right)\right]\right)
```

```math
X' = X + \text{Attn}(\text{LN}_1(X)), \qquad X'' = X' + \text{Dropout}\big(W_2 \text{GELU}(W_1 \text{LN}_2(X') + b_1) + b_2\big)
```

**Example (`NewGELU`):** For $`u = [1.0, -1.0]`$, $`\text{GELU}(1.0) \approx 0.841`$ and $`\text{GELU}(-1.0) \approx -0.159`$ (smoothly gating negative values instead of zeroing them like ReLU).

#### 4. Depth-Scaled Residual Initialization (`GPT._init_weights`)
Every block adds two residual branches (`attn` + `mlp`) to the residual stream, so over $`N`$ layers there are $`2N`$ additions. If each branch has variance $`\sigma^2`$, the sum's variance would grow as $`2N\sigma^2`$. To keep variance constant with depth, `minGPT` initializes standard weights with $`\mathcal{N}(0, 0.02^2)`$ and scales all `c_proj` weights by:

```math
\sigma_{\text{proj}} = \frac{0.02}{\sqrt{2N}}
```

For `gpt2` ($`N=12`$, $`2N=24`$), $`\sigma_{\text{proj}} = 0.02 / \sqrt{24} \approx 0.00408`$.

#### 5. Objective & Selective Weight Decay (`GPT.configure_optimizers`)
After final `ln_f` and `lm_head` (producing logits $`Z \in \mathbb{R}^{B \times T \times |V|}`$), `F.cross_entropy(..., ignore_index=-1)` minimizes next-token negative log-likelihood:

```math
\mathcal{L} = -\frac{1}{|\mathcal{M}|} \sum_{(b,t) \in \mathcal{M}} \log \frac{\exp(Z_{b,t,\, y_{b,t}})}{\sum_{v=1}^{|V|} \exp(Z_{b,t,v})}
```

**Example (loss & optimizer):** For a 4-class logit vector $`z_1 = [0.1, -0.5, 0.2, 1.2]`$ and true target index $`3`$:

```math
e^{z_1} \approx [1.105,\; 0.607,\; 1.221,\; 3.320] \xrightarrow{\text{sum } = 6.253} \hat{y}_1 \approx [0.177,\; 0.097,\; 0.195,\; 0.531], \qquad \mathcal{L}_1 = -\ln(0.531) \approx 0.633
```

In `configure_optimizers`, `minGPT` splits parameters into two AdamW groups: 2D `nn.Linear` weights receive `weight_decay` (e.g. `0.1`), while 1D biases, `LayerNorm` gains/biases, and `Embedding` tables receive `weight_decay = 0.0` so normalization scales and token lookup vectors aren't shrunk toward zero.
### License

MIT
