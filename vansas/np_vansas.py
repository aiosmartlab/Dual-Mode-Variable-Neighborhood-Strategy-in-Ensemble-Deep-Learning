"""
np-VaNSAS: Non-Population Variable Neighborhood Strategy Adaptive Search

Optimizes a J-dimensional solution vector Y where each element represents
a weight for an image augmentation method. The algorithm uses 5 Intelligence
Boxes (IB-1 to IB-5) selected probabilistically based on historical performance.
"""

import numpy as np
from copy import deepcopy

from utils import config
from classification.augmentation import compute_weights


class NpVaNSAS:
    """Non-population based VaNSAS for augmentation weight optimization."""

    NUM_IB = 5  # IB-1 through IB-5

    def __init__(
        self,
        fitness_fn,
        J: int = None,
        L: int = None,
        CR: float = None,
        F: float = None,
    ):
        """
        Args:
            fitness_fn: Callable(Y_vector) -> accuracy (float).
                        Evaluates a solution vector by training a model
                        with the corresponding augmentation weights.
            J: Dimensionality of the solution vector (number of aug methods).
            L: Maximum number of iterations.
            CR: Crossover rate.
            F: Differential evolution factor.
        """
        self.fitness_fn = fitness_fn
        self.J = J or config.NUM_AUG_METHODS
        self.L = L or config.VANSAS_MAX_ITER
        self.CR = CR or config.VANSAS_CR
        self.F = F or config.VANSAS_F

        # Current solution vector
        self.Y = None
        # Previous solution vector (for IB-5 / DE mutation)
        self.Y_prev = None
        # Best solution found so far
        self.Y_best = None
        self.best_accuracy = -np.inf

        # IB tracking statistics (Eq. 8)
        # ϑ_l: cumulative selection count
        self.theta = np.ones(self.NUM_IB)
        # γ_l: average accuracy achieved
        self.gamma = np.zeros(self.NUM_IB)
        # τ_l: count of times IB found a new best
        self.tau = np.zeros(self.NUM_IB)

        # History for analysis
        self.history = []

    def _init_solution(self):
        """Generate random initial solution vector."""
        self.Y = np.random.uniform(0.1, 1.0, size=self.J)
        self.Y_prev = self.Y.copy()
        self.Y_best = self.Y.copy()
        self.best_accuracy = self.fitness_fn(self.Y)
        self.history.append({
            "iteration": 0,
            "accuracy": self.best_accuracy,
            "weights": compute_weights(self.Y_best).tolist(),
        })

    def _select_ib(self) -> int:
        """Eq. (8): Probabilistic IB selection based on historical performance."""
        scores = self.theta + self.gamma + self.tau
        total = scores.sum()
        if total == 0:
            return np.random.randint(0, self.NUM_IB)
        probs = scores / total
        return np.random.choice(self.NUM_IB, p=probs)

    def _apply_ib(self, ib_index: int) -> np.ndarray:
        """Apply the selected Intelligence Box equation to generate a new Y.

        IB-1 (Eq. 3): Y_j(t+1) = R_jt                          (random restart)
        IB-2 (Eq. 4): Y_j(t+1) = R_jt if β >= CR else Y_jt     (crossover random)
        IB-3 (Eq. 5): Y_j(t+1) = Y_best if β >= CR else Y_jt   (crossover best)
        IB-4 (Eq. 6): Y_j(t+1) = Y_best if β >= CR else R_jt   (crossover best/rand)
        IB-5 (Eq. 7): Y_j(t+1) = Y_jt + F*(Y_best - Y_prev)    (DE mutation)
        """
        Y_new = np.zeros(self.J)
        R = np.random.uniform(0.1, 1.0, size=self.J)
        beta = np.random.uniform(0.0, 1.0, size=self.J)

        if ib_index == 0:  # IB-1
            Y_new = R

        elif ib_index == 1:  # IB-2
            for j in range(self.J):
                Y_new[j] = R[j] if beta[j] >= self.CR else self.Y[j]

        elif ib_index == 2:  # IB-3
            for j in range(self.J):
                Y_new[j] = self.Y_best[j] if beta[j] >= self.CR else self.Y[j]

        elif ib_index == 3:  # IB-4
            for j in range(self.J):
                Y_new[j] = self.Y_best[j] if beta[j] >= self.CR else R[j]

        elif ib_index == 4:  # IB-5
            Y_new = self.Y + self.F * (self.Y_best - self.Y_prev)
            Y_new = np.clip(Y_new, 0.01, 10.0)

        return Y_new

    def optimize(self) -> dict:
        """Run np-VaNSAS optimization loop.

        Returns:
            dict with keys: best_vector, best_weights, best_accuracy, history
        """
        print("=" * 60)
        print("np-VaNSAS Optimization Start")
        print("=" * 60)

        self._init_solution()

        for t in range(1, self.L + 1):
            # Select IB
            ib_idx = self._select_ib()
            ib_name = f"IB-{ib_idx + 1}"

            # Generate new solution
            Y_new = self._apply_ib(ib_idx)

            # Evaluate fitness
            accuracy = self.fitness_fn(Y_new)

            # Update IB statistics
            self.theta[ib_idx] += 1
            # Running average of accuracy for this IB
            n = self.theta[ib_idx]
            self.gamma[ib_idx] = (self.gamma[ib_idx] * (n - 1) + accuracy) / n

            # Update best
            found_new_best = False
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.Y_best = Y_new.copy()
                self.tau[ib_idx] += 1
                found_new_best = True

            # Update current and previous
            self.Y_prev = self.Y.copy()
            self.Y = Y_new.copy()

            self.history.append({
                "iteration": t,
                "accuracy": accuracy,
                "best_accuracy": self.best_accuracy,
                "ib_used": ib_name,
                "new_best": found_new_best,
                "weights": compute_weights(self.Y_best).tolist(),
            })

            print(
                f"  Iter {t:3d}/{self.L} | {ib_name} | "
                f"acc={accuracy:.4f} | best={self.best_accuracy:.4f}"
                f"{' *NEW BEST*' if found_new_best else ''}"
            )

        best_weights = compute_weights(self.Y_best)
        print("=" * 60)
        print(f"np-VaNSAS Complete | Best accuracy: {self.best_accuracy:.4f}")
        print(f"  Optimal weights: {np.round(best_weights, 4)}")
        print("=" * 60)

        return {
            "best_vector": self.Y_best.copy(),
            "best_weights": best_weights,
            "best_accuracy": self.best_accuracy,
            "history": self.history,
        }
