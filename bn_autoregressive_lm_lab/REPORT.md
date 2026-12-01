# AI Laboratory: Bayesian Networks and Autoregressive Language Models

**Deliverables:**
1. Python First-Order & Second-Order Models + Experiments: [`autoregressive_bn_lm.py`](autoregressive_bn_lm.py)
2. Interactive Jupyter Notebook: [`bn_autoregressive_lm_lab.ipynb`](bn_autoregressive_lm_lab.ipynb)
3. Complete Laboratory Report (Questions 1–14, CPTs, Outputs & LLM Reflection): This document

---

## 1. Part I–II: Probability, Autoregressive Decomposition & Bayesian Networks

### Question 1: Why is the chain-rule decomposition useful for generating text?
$$P(X_1, \dots, X_6) = P(X_1)\,P(X_2 \mid X_1)\,P(X_3 \mid X_1, X_2) \cdots P(X_6 \mid X_1, \dots, X_5)$$
Directly specifying or sampling from a full joint distribution over sequences of length $T$ requires $|V|^T - 1$ parameters, which grows exponentially with sentence length and makes direct sampling intractable. The chain-rule factorization converts a single high-dimensional joint problem into a sequence of conditional next-token distributions $P(X_t \mid X_1, \dots, X_{t-1})$. This lets an agent generate text **one token at a time** left-to-right: sample $x_1 \sim P(X_1)$, condition on $x_1$ to sample $x_2 \sim P(X_2 \mid x_1)$, and continue iteratively until `<END>`.

### Question 2: What independence assumption is made by the first-order Markov Bayesian network $X_1 \to X_2 \to X_3 \to X_4$?
By the directed chain $X_1 \to X_2 \to \dots \to X_T$, each variable $X_t$ is conditionally independent of all earlier non-adjacent ancestors given its immediate predecessor $X_{t-1}$:
$$P(X_t \mid X_1, \dots, X_{t-1}) = P(X_t \mid X_{t-1}) \quad \text{for all } t \ge 2$$
Equivalently, in conditional independence notation:
$$X_t \perp\!\!\!\perp \{X_1, \dots, X_{t-2}\} \mid X_{t-1}.$$

---

## 2. Part III–IV: Dataset & Conditional Probability Tables

### Training Corpus (6 Sentences, Lowercased & Tokenized with `<START>` / `<END>`)
1. `<START> the cat sat on the mat <END>`
2. `<START> the cat sat on the rug <END>`
3. `<START> the dog sat on the mat <END>`
4. `<START> the dog ran to the park <END>`
5. `<START> the cat ran to the park <END>`
6. `<START> the dog sat on the rug <END>`

Vocabulary ($|V| = 12$): `['<END>', '<START>', 'cat', 'dog', 'mat', 'on', 'park', 'ran', 'rug', 'sat', 'the', 'to']`.

### Question 3: First-Order Conditional Probability Distribution $P(\text{next} \mid \text{current})$
Using $P(w_j \mid w_i) = \frac{C(w_i, w_j)}{\sum_k C(w_i, w_k)}$ from [`autoregressive_bn_lm.py`](autoregressive_bn_lm.py):

| Current Word $w_i$ | Total Count $\sum_k C(w_i, w_k)$ | Non-Zero Next-Word Probabilities $P(w_j \mid w_i)$ | Zero-Probability Transitions (Examples) |
| :--- | :---: | :--- | :--- |
| **`the`** | `12` | `cat`: $3/12 = 0.2500$, `dog`: $3/12 = 0.2500$, `mat`: $2/12 = 0.1667$, `park`: $2/12 = 0.1667$, `rug`: $2/12 = 0.1667$ | `the`, `sat`, `ran`, `on`, `to`, `<END>` ($P=0$) |
| **`cat`** | `3` | `sat`: $2/3 = 0.6667$, `ran`: $1/3 = 0.3333$ | `the`, `cat`, `dog`, `on`, `to`, `mat`, `rug`, `park`, `<END>` ($P=0$) |
| **`dog`** | `3` | `sat`: $2/3 = 0.6667$, `ran`: $1/3 = 0.3333$ | `the`, `cat`, `dog`, `on`, `to`, `mat`, `rug`, `park`, `<END>` ($P=0$) |
| **`sat`** | `4` | `on`: $4/4 = 1.0000$ | All tokens other than `on` ($P=0$) |
| **`ran`** | `2` | `to`: $2/2 = 1.0000$ | All tokens other than `to` ($P=0$) |
| **`<START>`** | `6` | `the`: $6/6 = 1.0000$ | All tokens other than `the` ($P=0$) |
| **`on`** | `4` | `the`: $4/4 = 1.0000$ | All tokens other than `the` ($P=0$) |
| **`to`** | `2` | `the`: $2/2 = 1.0000$ | All tokens other than `the` ($P=0$) |
| **`mat` / `rug` / `park`** | `2 / 2 / 2` | `<END>`: $1.0000$ | All tokens other than `<END>` ($P=0$) |

Across all $11 \times 11 = 121$ possible `(non-<END> context, non-<START> next)` transitions, `17` are non-zero and **`104` are zero-probability transitions**.

---

## 3. Part V–VI: LLM Implementation & Code Inspection

### Behavioural Prompt Used (Part V)
```text
Write a simple Python implementation of a first-order autoregressive language model.
The model should:
1. take a list of tokenised sentences as training data;
2. count transitions between consecutive tokens;
3. construct the conditional distribution P(X_t | X_{t-1});
4. display the probabilities for a specified previous token;
5. predict the most probable next token;
6. generate a sentence by repeatedly sampling the next token;
7. stop when the <END> token is generated.
Do not use a machine-learning library or a pretrained language model. Use ordinary Python data structures and random sampling.
```

### Inspection Answers (Questions 4–7, referencing [`autoregressive_bn_lm.py`](autoregressive_bn_lm.py))

- **Question 4 (Where are transition counts stored?):**  
  In `FirstOrderMarkovLM.counts` (`defaultdict(Counter)`, line `34`), populated inside `fit()` (lines `43–45`): `self.counts[prev_tok][next_tok] += 1`.
- **Question 5 (Where is $P(X_t \mid X_{t-1})$ computed?):**  
  In `FirstOrderMarkovLM.fit()` (lines `49–53`), where `total = sum(next_counts.values())` and each entry is normalized: `tok: cnt / total`.
- **Question 6 (How does the program choose the next word—always most probable or sampling? Explain the difference.):**  
  `generate()` supports both modes:
  1. `mode="greedy"` (`predict_most_probable`, lines `68–73` & `94–98`) always picks $\arg\max_w P(w \mid w_{t-1})$, which is deterministic and collapses onto a single high-probability trajectory (here causing an infinite loop!).
  2. `mode="sample"` (`sample_next`, lines `75–81` & `99–102`) draws randomly from the categorical distribution using `rng.choices(tokens, weights=weights, k=1)[0]`, allowing all observed transitions to appear proportionally to their probabilities.
- **Question 7 (What happens if the program encounters a word for which no transition has been observed?):**  
  `get_distribution("bird")` returns `{}` (tested in `main()`, line `202`). Both `predict_most_probable` and `sample_next` return `None`, so `generate()` terminates cleanly via `break` instead of raising a `KeyError` or `ZeroDivisionError`.

---

## 4. Part VII: Probability Normalization Invariant Test

All observed rows in `FirstOrderMarkovLM` pass `check_normalization()` (lines `55–63`):

```text
sum_v P(v | <START>) = 1.000000
sum_v P(v | cat    ) = 1.000000
sum_v P(v | dog    ) = 1.000000
sum_v P(v | mat    ) = 1.000000
sum_v P(v | on     ) = 1.000000
sum_v P(v | park   ) = 1.000000
sum_v P(v | ran    ) = 1.000000
sum_v P(v | rug    ) = 1.000000
sum_v P(v | sat    ) = 1.000000
sum_v P(v | the    ) = 1.000000
sum_v P(v | to     ) = 1.000000
```

- **Question 8 (If one of the totals is `0.87`, what does this tell you about the implementation?):**  
  It proves the normalization invariant $\sum_v P(v \mid w) = 1$ is violated: the distribution is not a valid conditional probability distribution. Common bugs include dividing by the wrong denominator (e.g., total corpus tokens instead of $\sum_k C(w, w_k)$, or dropping `<END>` counts after computing the denominator) or mutating/filtering low-probability entries without renormalizing.

---

## 5. Part VIII–X: Next-Word Prediction, Sampling & Greedy vs. Sampling

### Next-Word Predictions (Part VIII — 5+ Preceding Words)
- `P(next | the)` $\to$ `{'cat': 0.25, 'dog': 0.25, 'mat': 0.1667, 'park': 0.1667, 'rug': 0.1667}`, $\arg\max = \text{cat/dog}$ (`0.25`)
- `P(next | cat)` $\to$ `{'ran': 0.3333, 'sat': 0.6667}`, $\arg\max = \text{sat}$ (`0.6667`)
- `P(next | dog)` $\to$ `{'ran': 0.3333, 'sat': 0.6667}`, $\arg\max = \text{sat}$ (`0.6667`)
- `P(next | sat)` $\to$ `{'on': 1.0}`, $\arg\max = \text{on}$ (`1.0`)
- `P(next | ran)` $\to$ `{'to': 1.0}`, $\arg\max = \text{to}$ (`1.0`)
- `P(next | mat)` $\to$ `{'<END>': 1.0}`, $\arg\max = \text{<END>}$ (`1.0`)

- **Question 9 (Probability model vs. human linguistic expectations):**  
  Not always. A human expects `"the"` at the end of `"sat on the ..."` to be followed by a location noun (`mat`/`rug`), not `"cat"` or `"dog"`, and expects `"the"` at the start of a sentence not to be followed by `"park"`. Because the 1st-order model collapses all occurrences of `"the"` into one state, `cat` and `dog` ($0.25$ each) outrank `mat`, `rug`, and `park` ($0.1667$ each) everywhere `"the"` appears. The probability model reflects raw local transition statistics under its Markov assumption, whereas human expectations track syntactic structure and long-range semantic context.

### 20 Sampled Sentences (Part IX — First-Order Model, Seeds `0..19`)
```text
 1. the park
 2. the rug
 3. the rug
 4. the mat
 5. the cat sat on the dog sat on the cat sat on the cat ran to the park
 6. the park
 7. the park
 8. the cat sat on the dog ran to the dog ran to the park
 9. the rug
10. the dog ran to the mat
11. the dog sat on the park
12. the mat
13. the mat
14. the park
15. the park
16. the cat sat on the cat sat on the rug
17. the dog sat on the mat
18. the park
19. the mat
20. the park
```

### Part X: Greedy vs. Sampling (5 Sentences Each)
- **Mode A (Greedy — 5 runs):**
  All 5 runs produce the identical non-terminating loop (cut off at `max_len=30`):
  `the dog sat on the dog sat on the dog sat on the dog sat on the dog sat on the dog sat on the dog sat on the dog`
- **Mode B (Sampling — 5 runs, seeds `100..104`):**
  1. `the dog sat on the dog sat on the dog ran to the dog ran to the cat ran to the rug`
  2. `the cat sat on the mat`
  3. `the mat`
  4. `the dog sat on the cat sat on the rug`
  5. `the rug`

- **Question 10 (Which mode produces more variation and why?):**  
  **Sampling (Mode B)** produces far more variation (`5` distinct sentences vs. `1` repeating sequence in Greedy). Greedy generation deterministically selects $\arg\max_w P(w \mid w_{\text{prev}})$ at every step, producing zero variation across runs—and here traps the first-order model in the cycle `the -> dog -> sat -> on -> the` because `P(dog | the) = 0.25 > P(mat | the) = 0.1667`. Sampling draws from the full conditional distribution, exploring valid branches and reaching `<END>`.

---

## 6. Part XI–XIII: Second-Order Bayesian Network & Model Comparison

### Question 11: How the Second-Order Model Differs from the First-Order Model
1. **Graph structure:** Each node $X_t$ ($t \ge 3$) now has two incoming parent edges ($X_{t-2} \to X_t \leftarrow X_{t-1}$) instead of one ($X_{t-1} \to X_t$).
2. **Conditional probability table:** CPT rows are indexed by ordered token pairs $(w_{t-2}, w_{t-1})$ instead of single tokens $w_{t-1}$, expanding theoretical table size from $\mathcal{O}(|V|^2)$ to $\mathcal{O}(|V|^3)$.
3. **Context available for prediction:** Two preceding tokens (`("on", "the")` vs `("to", "the")` vs `("<START>", "the")`), resolving whether `"the"` introduces a subject (`cat`/`dog`) or an object (`mat`/`rug`/`park`).
4. **Amount of data needed:** Substantially more training data is needed because counts are spread over $|V|^2$ conditioning pairs rather than $|V|$ single words.

### Second-Order CPTs (`P(X_t | X_{t-2}, X_{t-1})`, all sums = `1.000000`)
- `('<START>', '<START>')` $\to$ `{'the': 1.0}`
- `('<START>', 'the')` $\to$ `{'cat': 0.5, 'dog': 0.5}`
- `('the', 'cat')` $\to$ `{'ran': 0.3333, 'sat': 0.6667}`
- `('the', 'dog')` $\to$ `{'ran': 0.3333, 'sat': 0.6667}`
- `('cat', 'sat')` $\to$ `{'on': 1.0}` | `('dog', 'sat')` $\to$ `{'on': 1.0}`
- `('cat', 'ran')` $\to$ `{'to': 1.0}` | `('dog', 'ran')` $\to$ `{'to': 1.0}`
- `('sat', 'on')` $\to$ `{'the': 1.0}` | `('ran', 'to')` $\to$ `{'the': 1.0}`
- `('on', 'the')` $\to$ `{'mat': 0.5, 'rug': 0.5}`
- `('to', 'the')` $\to$ `{'park': 1.0}`
- `('the', 'mat')` / `('the', 'rug')` / `('the', 'park')` $\to$ `{'<END>': 1.0}`

### 20 Sampled Sentences (Second-Order Model, Seeds `0..19`)
```text
 1. the dog sat on the mat
 2. the dog sat on the mat
 3. the dog ran to the park
 4. the dog sat on the mat
 5. the cat sat on the mat
 6. the dog sat on the rug
 7. the dog sat on the rug
 8. the cat sat on the mat
 9. the dog ran to the park
10. the cat ran to the park
11. the cat sat on the rug
12. the dog sat on the rug
13. the dog sat on the mat
14. the dog sat on the mat
15. the dog sat on the mat
16. the cat sat on the mat
17. the cat sat on the rug
18. the dog sat on the rug
19. the dog sat on the mat
20. the dog sat on the rug
```

### First-Order vs. Second-Order Comparison (Part XIII)

| Metric | First-Order Model $P(X_t \mid X_{t-1})$ | Second-Order Model $P(X_t \mid X_{t-2}, X_{t-1})$ |
| :--- | :---: | :---: |
| **Observed Contexts** | `11` / `11` non-`<END>` tokens | `15` / `121` token pairs |
| **Zero-Probability Contexts** | `0` (of observed vocabulary words) | **`106`** / `121` possible context pairs |
| **Non-Zero Parameters (Transitions)** | `17` / `121` | `19` / `1,331` |
| **Zero-Probability Transitions** | `104` | `1,312` |
| **Unique Sampled Sentences (out of 20)** | `9` (many fragmented/looped) | `6` (exact valid sentences in domain) |
| **Qualitative Coherence** | **Low:** produces `"the park"`, `"the dog sat on the park"`, and runaway loops | **High:** 20/20 grammatical sentences matching corpus syntax (`"sat on the mat/rug"`, `"ran to the park"`) |

- **Question 12 (Why more context improves prediction yet makes estimation harder):**  
  Conditioning on more preceding tokens reduces conditional entropy and resolves ambiguities (e.g., `on the` $\to$ `mat/rug` vs `to the` $\to$ `park`). However, the number of rows in an explicit CPT grows exponentially as $|V|^{k}$ for a $k$-th order Markov model (`11` contexts for $k=1$, `121` for $k=2$, `1,331` for $k=3$). With a fixed finite dataset, most contexts appear zero or very few times (`106` zero-probability pairs here), causing severe **data sparsity**.

---

## 7. Part XV & Final Questions (Questions 13–14) & LLM Reflection

### Question 13: Why Approach B is Preferable to Approach A
- **Specifying the intended behaviour:** Approach B defines the exact probabilistic object ($P(X_t \mid X_{t-1})$ from transition counts + sampling generation), whereas Approach A ("Write a Python language model") leaves architecture, tokenization, and learning algorithm completely ambiguous.
- **Understanding the representation:** Knowing that the model is a conditional transition table lets us reason about Markov independence, context size, and sparsity.
- **Validating the generated implementation:** Explicit behavioral requirements allow targeted checks (e.g., does `counts` match hand counts for `the`?).
- **Testing probabilistic invariants:** We can test $\sum_v P(v \mid w) = 1.0$ for every context and verify unseen-word behavior.
- **Distinguishing implementation from model:** The Python dicts/loops are merely the engineering machinery; the mathematical model is the factorized Bayesian network.

### Question 14: What Did Thinking of the Language Model as a Bayesian Network Add?
1. **A representation of dependencies & factorisation of the joint distribution:** Viewing $X_1 \to X_2 \to \dots \to X_T$ (and $X_{t-2} \to X_t \leftarrow X_{t-1}$) makes the chain-rule factorization and conditional independence assumptions immediately transparent.
2. **A principled method for generation:** Sampling left-to-right ($x_t \sim P(X_t \mid \text{parents})$) is simply ancestral sampling in a directed acyclic graphical model.
3. **A way to understand increasing context & test implementations:** Adding parent edges directly visualizes why CPT size explodes exponentially and provides exact normalization and transition invariants to verify generated code.

### LLM Engineering Reflection & Example Corrected Code
- **How the LLM was used:** The LLM translated the behavioural specifications (Parts V and XII) into clean Python class scaffolds (`FirstOrderMarkovLM`, `SecondOrderMarkovLM`) using `collections.Counter` and `random.choices`.
- **Example of LLM-generated code inspected and corrected:**  
  In a typical initial draft, an LLM generates:
  ```python
  # Problematic LLM pattern: crashes on unseen word & can loop infinitely in greedy mode
  def next_word(probs, word):
      return max(probs[word], key=probs[word].get)  # KeyError on unseen word 'bird'
  ```
  and forgets `<START>` double-padding in the second-order model (`for t in range(2, len(seq))` misses predicting token 1 and token 2 if only one `<START>` is prepended!).  
  **Corrections applied after inspection:**
  1. Used safe `.get(prev_token, {})` lookup so unseen words like `'bird'` return `{}` gracefully instead of crashing with `KeyError`.
  2. Prepended `["<START>"] * order` in `tokenize_corpus()` so the second-order model learns both `("<START>", "<START>") -> X_1` and `("<START>", X_1) -> X_2` seamlessly.
  3. Added `check_normalization()` to assert $\sum_v P(v \mid \text{ctx}) = 1.0$ for all contexts and deterministic `max_len` bounds on `generate(mode="greedy")` to prevent infinite cycles.
