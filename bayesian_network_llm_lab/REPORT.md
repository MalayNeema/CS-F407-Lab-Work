# Laboratory Report: Building and Learning a Bayesian Network with an LLM

**Model:** Classic 4-Node Sprinkler Bayesian Network ($C \to R$, $C \to S$, $R, S \to W$)  
**Joint Factorization:**
$$P(C, R, S, W) = P(C)\,P(R \mid C)\,P(S \mid C)\,P(W \mid R, S)$$

---

## 1. Independent Mathematical Verification (Exact Inference Oracle)

Enumerating all $2^4 = 16$ binary configurations in [`bn_verification_and_exercises.py`](bn_verification_and_exercises.py) cross-validates every `pgmpy` `VariableElimination` query from [`llm_bn.ipynb`](llm_bn.ipynb) to machine precision ($< 10^{-12}$):

| Query | Prior $P(\text{Var}=1)$ | Posterior Result | Exact Oracle Match? |
| :--- | :---: | :---: | :---: |
| $P(\text{Rain}=1 \mid \text{WetGrass}=1)$ | `0.500000` | **`0.7047692307692308`** | Matches `0.7047692307692307` |
| $P(\text{Sprinkler}=1 \mid \text{WetGrass}=1)$ | `0.300000` | **`0.4278461538461539`** | Matches `0.4278461538461539` |
| $P(\text{Cloudy}=1 \mid \text{WetGrass}=1)$ | `0.500000` | **`0.5746153846153846`** | Matches `0.5746153846153845` |
| $P(\text{Rain}=1 \mid \text{WetGrass}=1, \text{Sprinkler}=0)$ | `0.500000` | **`0.9922022048937886`** | Matches `0.9922022048937886` |

<p align="center">
  <img src="figures/fig1_posterior_inference.png" width="700" alt="Exact Inference Priors vs Posteriors"/>
</p>

---

## 2. Code Audit of `Qwen2.5-Coder-1.5B-Instruct` Outputs

Before toggling `APPROVE_GENERATED_CODE = True` or `APPROVE_ESTIMATION_CODE = True`, static inspection of the raw LLM responses in `llm_bn.ipynb` catches five distinct failures:

### A. Inference Generation (`llm_inference_response`)
1. **Deprecated / Hallucinated API:** Imported `BayesianModel` (removed in modern `pgmpy`) instead of `DiscreteBayesianNetwork`, and called nonexistent `generated_model.query(...)` instead of `VariableElimination(generated_model).query(...)`.
2. **Row-Inverted CPDs:** Encoded `[[0.2, 0.8], [0.8, 0.2]]` for `Rain` and `[[0.5, 0.1], [0.1, 0.5]]` for `Sprinkler`—swapping `0=False` and `1=True` rows (and making `Sprinkler` fail to sum to 1: `0.5 + 0.1 = 0.6`, `0.1 + 0.5 = 0.6`).
3. **Malformed `WetGrass` CPD:** Supplied `evidence_card=[2]` instead of `[2, 2]` and values `[[0.01, 0.90, 0.90, 0.01], [0.90, 0.01, 0.90, 0.90]]` whose columns do not sum to 1 (`0.01 + 0.90 = 0.91`).

### B. Bayesian Estimation Generation (`llm_bayesian_response`)
1. **Constraint Violation (File I/O):** Ignored the pre-existing `data` DataFrame and inserted `pd.read_csv('your_data.csv')`, violating the explicit `"do not read or write files"` requirement.
2. **Incorrect Estimator API:** Passed `(data, ['Cloudy', ...])` to `BayesianEstimator(...)` (wrong argument signature) and called nonexistent `estimator.fit(...)` instead of `model.fit(data, estimator=DiscreteBayesianEstimator, prior_type="BDeu", equivalent_sample_size=10)`.

### C. Corrected `pgmpy` Snippets
Both corrected implementations are included in [`llm_bn_completed.ipynb`](llm_bn_completed.ipynb).

---

## 3. HW Exercise: Qualitative Predictions & Explaining Away

1. **$P(S=1 \mid W=1) = 0.4278$ (vs. prior $0.3000$):**  
   **Prediction: Increases.** Seeing wet grass raises support for both potential causes (`Sprinkler` and `Rain`).
2. **$P(C=1 \mid W=1) = 0.5746$ (vs. prior $0.5000$):**  
   **Prediction: Increases.** Wet grass strongly suggests rain (`0.7048`), which in turn makes `Cloudy=1` more likely than `Cloudy=0` (`0.8` vs. `0.2` rain rate).
3. **$P(R=1 \mid W=1, S=0) = 0.9922$ (vs. $0.7048$ given $W=1$ alone):**  
   **Prediction: Sharply increases ("Explaining Away").** In the V-structure $R \to W \leftarrow S$, `Rain` and `Sprinkler` are competing explanations for wet grass. Observing `Sprinkler=0` eliminates the sprinkler explanation, forcing nearly all probability mass onto `Rain=1` (`0.9922`, since $P(W=1 \mid R=0, S=0) = 0.01$ is tiny).

---

## 4. Classroom Exercise 1: Explaining `WetGrass` `TabularCPD` Columns

When `evidence=["Rain", "Sprinkler"]` and `evidence_card=[2, 2]`, `pgmpy` indexes columns in row-major / binary odometer order where the **last** parent (`Sprinkler`) cycles fastest:

| Column | Configuration | $P(\text{WetGrass}=0 \mid R, S)$ | $P(\text{WetGrass}=1 \mid R, S)$ | Column Sum |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `(Rain=0, Sprinkler=0)` | `0.99` | `0.01` | `1.00` |
| `1` | `(Rain=0, Sprinkler=1)` | `0.10` | `0.90` | `1.00` |
| `2` | `(Rain=1, Sprinkler=0)` | `0.10` | `0.90` | `1.00` |
| `3` | `(Rain=1, Sprinkler=1)` | `0.01` | `0.99` | `1.00` |

Permuting columns `(Rain=1, Sprinkler=0)` and `(Rain=1, Sprinkler=1)` passes `check_model()` (every column still sums to 1) while silently altering $P(R=1 \mid W=1)$ from `0.7048` to `0.7173`—illustrating why semantic tests are essential alongside structural checks.

---

## 5. Classroom Exercise 2: Sampling Variability & Parameter Estimation

<p align="center">
  <img src="figures/fig2_mle_convergence.png" width="650" alt="MLE Convergence vs Sample Size"/>
</p>

Running ancestral forward sampling (`bn_verification_and_exercises.py`) for `N = 100` across `seed in [1, 2, 3, 4, 5]`:

| Seed | $N(\text{Cloudy}=1)$ | MLE $\widehat{P}(R=1 \mid C=1)$ | BDeu (`ess=10`) $\widehat{P}(R=1 \mid C=1)$ | MLE Abs. Error vs. `0.80` |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `47` | `0.851064` | `0.817308` | `0.051064` |
| `2` | `51` | `0.784314` | `0.758929` | `0.015686` |
| `3` | `47` | `0.851064` | `0.817308` | `0.051064` |
| `4` | `47` | `0.808511` | `0.778846` | `0.008511` |
| `5` | `49` | `0.877551` | `0.842593` | `0.077551` |

<p align="center">
  <img src="figures/fig3_sampling_variability.png" width="650" alt="Sampling Variability Across Seeds"/>
</p>

**Scientific Explanation:** Because $P(C=1) = 0.5$, a dataset of size $N=100$ yields roughly $47\text{–}51$ observations with `Cloudy=1`. A binomial proportion with true $p=0.8$ and $n \approx 49$ has standard error $\sqrt{0.8 \cdot 0.2 / 49} \approx 0.057$. Fluctuations around $0.8$ across seeds reflect natural **finite-sample sampling variability**; the BDeu estimator (`ess=10`, adding `2.5` pseudo-counts to each cell `(R, C)`) pulls extreme small-sample estimates slightly toward the symmetric uniform prior `0.5`.
