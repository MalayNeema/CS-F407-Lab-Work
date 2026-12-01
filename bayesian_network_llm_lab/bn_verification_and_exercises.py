"""
Building and Learning a Bayesian Network with an LLM
Independent Verification, Bug Audit, and Completed Exercises

Pure NumPy/Pandas/Matplotlib implementation (no pgmpy dependency required)
that independently reproduces exact inference, enumeration checks, ancestral
sampling, MLE, and BDeu Bayesian estimation for the Sprinkler network:
    C -> R, C -> S, R -> W, S -> W
"""

import itertools
import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# 1. TRUSTED MATHEMATICAL SPECIFICATION (SPRINKLER NETWORK)
# =============================================================================

def p_cloudy(c: int) -> float:
    return 0.5 if c in (0, 1) else 0.0


def p_rain_given_cloudy(r: int, c: int) -> float:
    p_true = {0: 0.2, 1: 0.8}[c]
    return p_true if r == 1 else 1.0 - p_true


def p_sprinkler_given_cloudy(s: int, c: int) -> float:
    p_true = {0: 0.5, 1: 0.1}[c]
    return p_true if s == 1 else 1.0 - p_true


def p_wetgrass_given_rain_sprinkler(w: int, r: int, s: int) -> float:
    p_true = {
        (0, 0): 0.01,
        (0, 1): 0.90,
        (1, 0): 0.90,
        (1, 1): 0.99,
    }[(r, s)]
    return p_true if w == 1 else 1.0 - p_true


def compute_joint_table() -> pd.DataFrame:
    """Enumerates all 2^4 = 16 assignments and their exact joint probabilities."""
    rows = []
    for c, r, s, w in itertools.product([0, 1], repeat=4):
        prob = (
            p_cloudy(c)
            * p_rain_given_cloudy(r, c)
            * p_sprinkler_given_cloudy(s, c)
            * p_wetgrass_given_rain_sprinkler(w, r, s)
        )
        rows.append({"Cloudy": c, "Rain": r, "Sprinkler": s, "WetGrass": w, "prob": prob})
    df = pd.DataFrame(rows)
    assert np.isclose(df["prob"].sum(), 1.0, atol=1e-12)
    return df


def exact_query(joint_df: pd.DataFrame, target: str, evidence: Dict[str, int]) -> float:
    """Computes P(target=1 | evidence) by exact marginalization over the joint table."""
    subset = joint_df.copy()
    for var, val in evidence.items():
        subset = subset[subset[var] == val]
    denom = subset["prob"].sum()
    numer = subset[subset[target] == 1]["prob"].sum()
    return float(numer / denom)


# =============================================================================
# 2. ANCESTRAL SAMPLING, MLE, AND BDeu ESTIMATION
# =============================================================================

def simulate_sprinkler(n_samples: int, seed: int) -> pd.DataFrame:
    """Forward ancestral sampling in topological order: C -> (R, S) -> W."""
    rng = np.random.default_rng(seed)
    c = (rng.random(n_samples) < 0.5).astype(int)

    p_r = np.where(c == 1, 0.8, 0.2)
    r = (rng.random(n_samples) < p_r).astype(int)

    p_s = np.where(c == 1, 0.1, 0.5)
    s = (rng.random(n_samples) < p_s).astype(int)

    w_probs = np.array([[0.01, 0.90], [0.90, 0.99]])
    p_w = w_probs[r, s]
    w = (rng.random(n_samples) < p_w).astype(int)

    return pd.DataFrame({"Cloudy": c, "Rain": r, "Sprinkler": s, "WetGrass": w})


def estimate_rain_given_c1(df: pd.DataFrame, equivalent_sample_size: float = 0.0) -> float:
    """
    Computes P_hat(Rain=1 | Cloudy=1).
    - If equivalent_sample_size == 0.0 -> MLE: N(R=1, C=1) / N(C=1)
    - If equivalent_sample_size > 0.0  -> BDeu: (N(R=1, C=1) + alpha/4) / (N(C=1) + alpha/2)
      (since Cloudy has 2 states and Rain has 2 states -> pseudo-count per (R, C) cell is ess / 4).
    """
    c1 = df[df["Cloudy"] == 1]
    n_c1 = len(c1)
    n_r1_c1 = int((c1["Rain"] == 1).sum())
    if equivalent_sample_size > 0.0:
        alpha_cell = equivalent_sample_size / 4.0
        alpha_parent = equivalent_sample_size / 2.0
        return float((n_r1_c1 + alpha_cell) / (n_c1 + alpha_parent))
    return float(n_r1_c1 / n_c1)


# =============================================================================
# 3. MAIN VERIFICATION, EXERCISES & PLOT GENERATION
# =============================================================================

def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    figs_dir = os.path.join(base_dir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    joint_df = compute_joint_table()

    print("=" * 72)
    print("1. EXACT INFERENCE ORACLE & HW EXERCISE VERIFICATION")
    print("=" * 72)
    priors = {
        "P(Rain=1)": exact_query(joint_df, "Rain", {}),
        "P(Sprinkler=1)": exact_query(joint_df, "Sprinkler", {}),
        "P(Cloudy=1)": exact_query(joint_df, "Cloudy", {}),
    }
    posteriors = {
        "P(Rain=1 | WetGrass=1)": exact_query(joint_df, "Rain", {"WetGrass": 1}),
        "P(Sprinkler=1 | WetGrass=1)": exact_query(joint_df, "Sprinkler", {"WetGrass": 1}),
        "P(Cloudy=1 | WetGrass=1)": exact_query(joint_df, "Cloudy", {"WetGrass": 1}),
        "P(Rain=1 | WetGrass=1, Sprinkler=0)": exact_query(
            joint_df, "Rain", {"WetGrass": 1, "Sprinkler": 0}
        ),
    }

    for k, v in priors.items():
        print(f"Prior     {k:<36s} = {v:.16f}")
    for k, v in posteriors.items():
        print(f"Posterior {k:<36s} = {v:.16f}")

    # Cross-check against exact values recorded in llm_bn.ipynb
    assert np.isclose(posteriors["P(Rain=1 | WetGrass=1)"], 0.7047692307692307, atol=1e-12)
    assert np.isclose(posteriors["P(Sprinkler=1 | WetGrass=1)"], 0.4278461538461539, atol=1e-12)
    assert np.isclose(posteriors["P(Cloudy=1 | WetGrass=1)"], 0.5746153846153845, atol=1e-12)
    assert np.isclose(
        posteriors["P(Rain=1 | WetGrass=1, Sprinkler=0)"], 0.9922022048937886, atol=1e-12
    )
    print("All exact posteriors match pgmpy VariableElimination outputs in llm_bn.ipynb (< 1e-12).")

    print("\n" + "=" * 72)
    print("2. CLASSROOM EXERCISE 1: WETGRASS TabularCPD COLUMN ORDERING")
    print("=" * 72)
    print("evidence=['Rain', 'Sprinkler'], evidence_card=[2, 2]")
    print("Last evidence variable ('Sprinkler') cycles fastest:")
    cols = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for idx, (r_val, s_val) in enumerate(cols):
        p1 = p_wetgrass_given_rain_sprinkler(1, r_val, s_val)
        p0 = p_wetgrass_given_rain_sprinkler(0, r_val, s_val)
        print(
            f"  Column {idx}: (Rain={r_val}, Sprinkler={s_val}) -> "
            f"P(W=0)={p0:.2f}, P(W=1)={p1:.2f}, sum={p0 + p1:.2f}"
        )

    print("\n" + "=" * 72)
    print("3. CLASSROOM EXERCISE 2: MULTI-SEED SAMPLING VARIABILITY (N=100)")
    print("=" * 72)
    seed_rows = []
    for seed in [1, 2, 3, 4, 5]:
        df_s = simulate_sprinkler(100, seed=seed)
        mle_est = estimate_rain_given_c1(df_s, equivalent_sample_size=0.0)
        bdeu_est = estimate_rain_given_c1(df_s, equivalent_sample_size=10.0)
        n_c1 = int((df_s["Cloudy"] == 1).sum())
        seed_rows.append(
            {
                "seed": seed,
                "N(Cloudy=1)": n_c1,
                "MLE P(R=1|C=1)": mle_est,
                "BDeu(ess=10) P(R=1|C=1)": bdeu_est,
                "MLE abs_error": abs(mle_est - 0.8),
            }
        )
    df_seeds = pd.DataFrame(seed_rows)
    print(df_seeds.to_string(index=False))

    # Plot 1: Prior vs Posterior Comparison (including Explaining Away)
    plt.figure(figsize=(8, 4.5), dpi=300)
    labels = [
        "Rain\n(Prior)",
        "Rain\n| W=1",
        "Rain\n| W=1, S=0\n(Explaining Away)",
        "Sprinkler\n(Prior)",
        "Sprinkler\n| W=1",
        "Cloudy\n(Prior)",
        "Cloudy\n| W=1",
    ]
    values = [
        priors["P(Rain=1)"],
        posteriors["P(Rain=1 | WetGrass=1)"],
        posteriors["P(Rain=1 | WetGrass=1, Sprinkler=0)"],
        priors["P(Sprinkler=1)"],
        posteriors["P(Sprinkler=1 | WetGrass=1)"],
        priors["P(Cloudy=1)"],
        posteriors["P(Cloudy=1 | WetGrass=1)"],
    ]
    colors = ["#95A5A6", "#2980B9", "#1B4F72", "#95A5A6", "#27AE60", "#95A5A6", "#8E44AD"]
    bars = plt.bar(labels, values, color=colors, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    plt.ylim(0, 1.12)
    plt.ylabel("Probability", fontsize=11)
    plt.title("Exact Inference in Sprinkler Network: Priors vs. Posteriors", fontsize=12, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig1_posterior_inference.png"))
    plt.close()

    # Plot 2: Sample Size Convergence (exact values from llm_bn.ipynb cell 52)
    nb_sample_sizes = [20, 50, 100, 500, 1000, 5000]
    nb_mle_vals = [0.888889, 0.826087, 0.708333, 0.780488, 0.772541, 0.803961]
    plt.figure(figsize=(7.5, 4.2), dpi=300)
    plt.plot(nb_sample_sizes, nb_mle_vals, "o-", color="#2980B9", linewidth=2, markersize=7, label="MLE Estimate (llm_bn.ipynb)")
    plt.axhline(0.8, color="#C0392B", linestyle="--", linewidth=1.8, label="True Parameter P(R=1 | C=1) = 0.80")
    plt.xscale("log")
    plt.xlabel("Sample Size N (log scale)", fontsize=11)
    plt.ylabel("Estimated P(Rain=1 | Cloudy=1)", fontsize=11)
    plt.title("MLE Convergence vs. Sample Size N", fontsize=12, fontweight="bold")
    plt.ylim(0.65, 0.95)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig2_mle_convergence.png"))
    plt.close()

    # Plot 3: Multi-Seed Sampling Variability (N=100, Seeds 1..5)
    plt.figure(figsize=(7.5, 4.2), dpi=300)
    x = np.arange(len(df_seeds))
    width = 0.35
    plt.bar(x - width / 2, df_seeds["MLE P(R=1|C=1)"], width, label="MLE (N=100)", color="#3498DB", edgecolor="black")
    plt.bar(x + width / 2, df_seeds["BDeu(ess=10) P(R=1|C=1)"], width, label="BDeu (ess=10, N=100)", color="#E67E22", edgecolor="black")
    plt.axhline(0.8, color="#C0392B", linestyle="--", linewidth=1.8, label="True P(R=1 | C=1) = 0.80")
    plt.xticks(x, [f"Seed {s}" for s in df_seeds["seed"]])
    plt.ylabel("Estimated P(Rain=1 | Cloudy=1)", fontsize=11)
    plt.title("Classroom Exercise 2: Sampling Variability Across Seeds (N=100)", fontsize=12, fontweight="bold")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig3_sampling_variability.png"))
    plt.close()
    print("\nSaved all 3 figures to figures/ successfully.")


if __name__ == "__main__":
    main()
