"""
AI Laboratory: Bayesian Networks and Autoregressive Language Models
First-Order and Second-Order Markov / Bayesian Network Language Models

Uses ordinary Python data structures (dict, Counter, random) — no ML library
or pretrained language model.
"""

from collections import Counter, defaultdict
import random
from typing import Dict, List, Optional, Tuple


DATASET = [
    "the cat sat on the mat",
    "the cat sat on the rug",
    "the dog sat on the mat",
    "the dog ran to the park",
    "the cat ran to the park",
    "the dog sat on the rug",
]


def tokenize_corpus(sentences: List[str], order: int = 1) -> List[List[str]]:
    """Lowercases text, splits into word tokens, and pads with <START> and <END>."""
    prefix = ["<START>"] * order
    return [prefix + s.lower().split() + ["<END>"] for s in sentences]


class FirstOrderMarkovLM:
    """First-order autoregressive language model: P(X_t | X_{t-1})."""

    def __init__(self) -> None:
        self.counts: Dict[str, Counter] = defaultdict(Counter)
        self.probabilities: Dict[str, Dict[str, float]] = {}
        self.vocab: List[str] = []

    def fit(self, sentences: List[str]) -> None:
        tokenised = tokenize_corpus(sentences, order=1)
        vocab_set = set()
        for seq in tokenised:
            vocab_set.update(seq)
            for t in range(1, len(seq)):
                prev_tok, next_tok = seq[t - 1], seq[t]
                self.counts[prev_tok][next_tok] += 1

        self.vocab = sorted(vocab_set)
        self.probabilities = {}
        for prev_tok, next_counts in self.counts.items():
            total = sum(next_counts.values())
            self.probabilities[prev_tok] = {
                tok: cnt / total for tok, cnt in sorted(next_counts.items())
            }

    def check_normalization(self, tol: float = 1e-9) -> Dict[str, float]:
        """Verifies sum_v P(v | w) == 1.0 for every observed conditioning word w."""
        totals: Dict[str, float] = {}
        for word, dist in self.probabilities.items():
            total = sum(dist.values())
            totals[word] = total
            if abs(total - 1.0) > tol:
                raise AssertionError(f"Normalization failed for '{word}': total={total}")
        return totals

    def get_distribution(self, prev_token: str) -> Dict[str, float]:
        return self.probabilities.get(prev_token, {})

    def predict_most_probable(self, prev_token: str) -> Optional[Tuple[str, float]]:
        dist = self.get_distribution(prev_token)
        if not dist:
            return None
        best_tok = max(dist.items(), key=lambda kv: (kv[1], kv[0]))
        return best_tok

    def sample_next(self, prev_token: str, rng: random.Random) -> Optional[str]:
        dist = self.get_distribution(prev_token)
        if not dist:
            return None
        tokens = list(dist.keys())
        weights = list(dist.values())
        return rng.choices(tokens, weights=weights, k=1)[0]

    def generate(
        self,
        mode: str = "sample",
        max_len: int = 30,
        seed: Optional[int] = None,
    ) -> str:
        rng = random.Random(seed) if seed is not None else random.Random()
        curr = "<START>"
        generated: List[str] = []

        for _ in range(max_len):
            if mode == "greedy":
                pred = self.predict_most_probable(curr)
                if pred is None:
                    break
                nxt = pred[0]
            elif mode == "sample":
                nxt = self.sample_next(curr, rng)
                if nxt is None:
                    break
            else:
                raise ValueError(f"Unknown generation mode: {mode}")

            if nxt == "<END>":
                break
            generated.append(nxt)
            curr = nxt

        return " ".join(generated)


class SecondOrderMarkovLM:
    """Second-order autoregressive language model: P(X_t | X_{t-2}, X_{t-1})."""

    def __init__(self) -> None:
        self.counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.probabilities: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.vocab: List[str] = []

    def fit(self, sentences: List[str]) -> None:
        tokenised = tokenize_corpus(sentences, order=2)
        vocab_set = set()
        for seq in tokenised:
            vocab_set.update(seq)
            for t in range(2, len(seq)):
                ctx = (seq[t - 2], seq[t - 1])
                next_tok = seq[t]
                self.counts[ctx][next_tok] += 1

        self.vocab = sorted(vocab_set)
        self.probabilities = {}
        for ctx, next_counts in self.counts.items():
            total = sum(next_counts.values())
            self.probabilities[ctx] = {
                tok: cnt / total for tok, cnt in sorted(next_counts.items())
            }

    def check_normalization(self, tol: float = 1e-9) -> Dict[Tuple[str, str], float]:
        """Verifies sum_v P(v | w1, w2) == 1.0 for every observed context."""
        totals: Dict[Tuple[str, str], float] = {}
        for ctx, dist in self.probabilities.items():
            total = sum(dist.values())
            totals[ctx] = total
            if abs(total - 1.0) > tol:
                raise AssertionError(f"Normalization failed for {ctx}: total={total}")
        return totals

    def get_distribution(self, ctx: Tuple[str, str]) -> Dict[str, float]:
        return self.probabilities.get(ctx, {})

    def predict_most_probable(self, ctx: Tuple[str, str]) -> Optional[Tuple[str, float]]:
        dist = self.get_distribution(ctx)
        if not dist:
            return None
        return max(dist.items(), key=lambda kv: (kv[1], kv[0]))

    def sample_next(self, ctx: Tuple[str, str], rng: random.Random) -> Optional[str]:
        dist = self.get_distribution(ctx)
        if not dist:
            return None
        tokens = list(dist.keys())
        weights = list(dist.values())
        return rng.choices(tokens, weights=weights, k=1)[0]

    def generate(
        self,
        mode: str = "sample",
        max_len: int = 30,
        seed: Optional[int] = None,
    ) -> str:
        rng = random.Random(seed) if seed is not None else random.Random()
        prev2, prev1 = "<START>", "<START>"
        generated: List[str] = []

        for _ in range(max_len):
            ctx = (prev2, prev1)
            if mode == "greedy":
                pred = self.predict_most_probable(ctx)
                if pred is None:
                    break
                nxt = pred[0]
            elif mode == "sample":
                nxt = self.sample_next(ctx, rng)
                if nxt is None:
                    break
            else:
                raise ValueError(f"Unknown generation mode: {mode}")

            if nxt == "<END>":
                break
            generated.append(nxt)
            prev2, prev1 = prev1, nxt

        return " ".join(generated)


def main() -> None:
    print("=" * 74)
    print("BAYESIAN NETWORKS AND AUTOREGRESSIVE LANGUAGE MODELS LAB")
    print("=" * 74)

    # 1. Fit First-Order Model
    lm1 = FirstOrderMarkovLM()
    lm1.fit(DATASET)
    totals1 = lm1.check_normalization()

    print("\n--- PART IV & VIII: FIRST-ORDER CPTs & ARGMAX PREDICTIONS ---")
    for word in ["<START>", "the", "cat", "dog", "sat", "ran", "on", "to", "mat", "rug", "park"]:
        dist = lm1.get_distribution(word)
        best = lm1.predict_most_probable(word)
        formatted = {k: round(v, 4) for k, v in dist.items()}
        print(f"P(next | {word:<7s}) = {formatted} | argmax = {best}")

    print("\nUnseen word test ('bird'):", lm1.get_distribution("bird"))

    print("\n--- PART VII: FIRST-ORDER PROBABILITY NORMALIZATION CHECK ---")
    for word, tot in sorted(totals1.items()):
        print(f"  sum_v P(v | {word:<7s}) = {tot:.6f}")

    # 2. First-Order Generation: 20 sampled sentences + Greedy vs Sampling (5 each)
    print("\n--- PART IX: 20 SAMPLED SENTENCES (FIRST-ORDER, SEEDS 0..19) ---")
    sampled_20_order1 = [lm1.generate(mode="sample", seed=i) for i in range(20)]
    for i, s in enumerate(sampled_20_order1, 1):
        print(f"  {i:2d}. {s}")

    print("\n--- PART X: GREEDY vs SAMPLING (5 SENTENCES EACH, FIRST-ORDER) ---")
    print("Mode A (Greedy):")
    for i in range(5):
        print(f"  {i+1}. {lm1.generate(mode='greedy', seed=100 + i)}")
    print("Mode B (Sampling):")
    for i in range(5):
        print(f"  {i+1}. {lm1.generate(mode='sample', seed=100 + i)}")

    # 3. Fit Second-Order Model
    lm2 = SecondOrderMarkovLM()
    lm2.fit(DATASET)
    totals2 = lm2.check_normalization()

    print("\n--- PART XI & XII: SECOND-ORDER CPTs ---")
    for ctx in sorted(lm2.probabilities.keys()):
        dist = {k: round(v, 4) for k, v in lm2.get_distribution(ctx).items()}
        print(f"P(next | {str(ctx):<22s}) = {dist} | sum = {totals2[ctx]:.6f}")

    print("\n--- PART XIII: 20 SAMPLED SENTENCES (SECOND-ORDER, SEEDS 0..19) ---")
    sampled_20_order2 = [lm2.generate(mode="sample", seed=i) for i in range(20)]
    for i, s in enumerate(sampled_20_order2, 1):
        print(f"  {i:2d}. {s}")

    # Quantitative comparison metrics
    # Non-terminal tokens that can precede another token:
    # For order 1: vocab minus <END> (10 contexts) x vocab minus <START> (10 targets) = 100 possible transitions
    non_end_vocab = [w for w in lm1.vocab if w != "<END>"]
    non_start_vocab = [w for w in lm1.vocab if w != "<START>"]

    nonzero_params_1 = sum(len(d) for d in lm1.probabilities.values())
    total_possible_1 = len(non_end_vocab) * len(non_start_vocab)
    zero_transitions_1 = total_possible_1 - nonzero_params_1

    # For order 2: possible context pairs from non-<END> tokens + ('<START>', '<START>')
    # Over the full vocabulary pairs V_ctx x V_target:
    # Context pairs (w_{t-2}, w_{t-1}) where w_{t-1} != <END>:
    v_ctx1 = non_end_vocab  # 10 tokens
    all_ctx_pairs = [(w1, w2) for w1 in v_ctx1 for w2 in v_ctx1]  # 100 context pairs
    observed_ctx_2 = len(lm2.probabilities)
    unobserved_ctx_2 = len(all_ctx_pairs) - observed_ctx_2
    nonzero_params_2 = sum(len(d) for d in lm2.probabilities.values())
    zero_transitions_2 = len(all_ctx_pairs) * len(non_start_vocab) - nonzero_params_2

    print("\n--- PART XIII: FIRST-ORDER vs SECOND-ORDER COMPARISON ---")
    print(f"Vocabulary size (including <START>, <END>): {len(lm1.vocab)} -> {lm1.vocab}")
    print(f"First-order : observed contexts={len(lm1.probabilities)}/{len(non_end_vocab)}, "
          f"non-zero transitions={nonzero_params_1}/{total_possible_1}, "
          f"zero-prob transitions={zero_transitions_1}, "
          f"unique sampled sentences (of 20)={len(set(sampled_20_order1))}")
    print(f"Second-order: observed contexts={observed_ctx_2}/{len(all_ctx_pairs)}, "
          f"zero-prob contexts={unobserved_ctx_2}, "
          f"non-zero transitions={nonzero_params_2}/{len(all_ctx_pairs)*len(non_start_vocab)}, "
          f"zero-prob transitions={zero_transitions_2}, "
          f"unique sampled sentences (of 20)={len(set(sampled_20_order2))}")


if __name__ == "__main__":
    main()
