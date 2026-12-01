# Bayesian Networks and Autoregressive Language Models

A complete AI laboratory exploring the connection between **Bayesian networks**, the **chain rule of probability**, **Markov language models** (1st-order and 2nd-order), and **modern autoregressive language models**.

## Repository Structure

```
bn_autoregressive_lm_lab/
├── autoregressive_bn_lm.py          # 1st & 2nd-order Markov LMs, CPTs, tests & generation
├── bn_autoregressive_lm_lab.ipynb   # Executed interactive Jupyter Notebook
├── REPORT.md                        # Complete answers to Questions 1-14, CPTs, outputs & reflection
├── requirements.txt                 # Pure Python standard library (3.9+)
├── .gitignore                       # Python/Jupyter ignore rules
└── README.md                        # Repository overview
```

## Quick Start

```bash
python autoregressive_bn_lm.py
```

## Key Experimental Highlights

- **Probability Normalization Invariant:** Every context in both the 1st-order (`11` contexts) and 2nd-order (`15` contexts) models satisfies $\sum_v P(v \mid \text{context}) = 1.000000$.
- **Greedy vs. Sampling (1st-Order):** Greedy decoding traps the 1st-order model in an infinite cycle (`the dog sat on the dog sat on ...`) because `P(dog|the)=0.25 > P(mat|the)=0.1667`, whereas sampling terminates and generates diverse sentences (`9` unique in 20 samples).
- **1st-Order vs. 2nd-Order Comparison:** Increasing context from $X_{t-1}$ to $(X_{t-2}, X_{t-1})$ eliminates ungrammatical cross-overs (`20/20` coherent domain sentences) at the cost of sparsity (`106/121` zero-probability context pairs).

See [`REPORT.md`](REPORT.md) for all CPTs, generated samples, and answers to Questions 1–14.
