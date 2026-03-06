
import numpy as np
from copy import deepcopy

from utils import config
from classification.augmentation import compute_weights


class PopVaNSAS:
    """Population-based VaNSAS for augmentation weight optimization."""

    IB_LABELS = ["IB-1", "IB-3", "IB-4", "IB-5", "IB-6", "IB-10"]
    NUM_IB = 6

    def __init__(
        self,
        fitness_fn,
        J: int = None,
        L: int = None,
        pop_size: int = None,
        rho: float = None,
        gamma_factor: float = None,
        omega: float = None,
        F1: float = None,
        F2: float = None,
    ):
        """
        Args:
            fitness_fn: Callable(Y_vector) -> accuracy (float).
            J: Dimensionality of the solution vector (number of aug methods).
            L: Maximum number of iterations.
            pop_size: Number of solution vectors in the population.
            rho: ρ factor for IB equations.
            gamma_factor: γ factor for IB-5 (Eq. 12).
            omega: ω inertia weight for IB-6 (Eq. 13).
            F1: F1 factor for IB-6 (Eq. 13).
            F2: F2 factor for IB-6 (Eq. 13).
        """
        self.fitness_fn = fitness_fn
        self.J = J or config.NUM_AUG_METHODS
        self.L = L or config.VANSAS_MAX_ITER
        self.I = pop_size or config.POP_SIZE
        self.rho = rho or config.POP_RHO
        self.gamma_factor = gamma_factor or config.POP_GAMMA
        self.omega = omega or config.POP_OMEGA
        self.F1 = F1 or config.POP_F1
        self.F2 = F2 or config.POP_F2

        # Population: I vectors of dimension J
        self.population = None
        self.fitness = None

        # Global best
        self.Y_gbest = None
        self.gbest_accuracy = -np.inf

        # IB tracking statistics (Eq. 8)
        self.theta = np.ones(self.NUM_IB)
        self.gamma_stat = np.zeros(self.NUM_IB)
        self.tau = np.zeros(self.NUM_IB)

        # History
        self.history = []

    def _init_population(self):
        """Generate random initial population and evaluate fitness."""
        self.population = np.random.uniform(0.1, 1.0, size=(self.I, self.J))
        self.fitness = np.zeros(self.I)

        for i in range(self.I):
            self.fitness[i] = self.fitness_fn(self.population[i])

        best_idx = np.argmax(self.fitness)
        self.Y_gbest = self.population[best_idx].copy()
        self.gbest_accuracy = self.fitness[best_idx]

        self.history.append({
            "iteration": 0,
            "best_accuracy": self.gbest_accuracy,
            "mean_accuracy": np.mean(self.fitness),
            "weights": compute_weights(self.Y_gbest).tolist(),
        })
        print(f"  Init | best={self.gbest_accuracy:.4f} | mean={np.mean(self.fitness):.4f}")

    def _select_ib(self) -> int:
        """Eq. (8): Probabilistic IB selection based on historical performance."""
        scores = self.theta + self.gamma_stat + self.tau
        total = scores.sum()
        if total == 0:
            return np.random.randint(0, self.NUM_IB)
        probs = scores / total
        return np.random.choice(self.NUM_IB, p=probs)

    def _random_indices(self, exclude_i: int, count: int = 3):
        """Pick `count` distinct random population indices, excluding `exclude_i`."""
        candidates = [idx for idx in range(self.I) if idx != exclude_i]
        chosen = np.random.choice(candidates, size=min(count, len(candidates)), replace=False)
        return chosen

    def _apply_ib(self, ib_local_idx: int, i: int) -> np.ndarray:
        """Apply the selected Intelligence Box to individual i.

        IB-1  (Eq. 9):  Y_ijt = [(1-ρ)*Y_r + ρ*Y_m] * Y_r
        IB-3  (Eq. 10): Y_ijt = Y_r + ρ*(Y_m - Y_n)
        IB-4  (Eq. 11): Y_ijt = Y_gbest + ρ*(Y_m - Y_n)
        IB-5  (Eq. 12): Y_ijt = ρ*Y_gbest + (1-ρ)*Y_r + γ*(Y_m - Y_n)
        IB-6  (Eq. 13): Y_ijt = ω*Y_h + R_h*F1*(Y_h - Y_r) + R_h*F2*(Y_gbest - Y_h)
        IB-10 (Eq. 14): Y_ijt = R_hit  (random restart)
        """
        indices = self._random_indices(i, count=4)
        r_idx = indices[0]
        m_idx = indices[1] if len(indices) > 1 else indices[0]
        n_idx = indices[2] if len(indices) > 2 else indices[0]
        h_idx = indices[3] if len(indices) > 3 else indices[0]

        Y_r = self.population[r_idx]
        Y_m = self.population[m_idx]
        Y_n = self.population[n_idx]
        Y_h = self.population[h_idx]
        R_h = np.random.uniform(0.0, 1.0, size=self.J)

        if ib_local_idx == 0:  # IB-1 (Eq. 9)
            Y_new = ((1 - self.rho) * Y_r + self.rho * Y_m) * Y_r

        elif ib_local_idx == 1:  # IB-3 (Eq. 10)
            Y_new = Y_r + self.rho * (Y_m - Y_n)

        elif ib_local_idx == 2:  # IB-4 (Eq. 11)
            Y_new = self.Y_gbest + self.rho * (Y_m - Y_n)

        elif ib_local_idx == 3:  # IB-5 (Eq. 12)
            Y_new = (self.rho * self.Y_gbest
                     + (1 - self.rho) * Y_r
                     + self.gamma_factor * (Y_m - Y_n))

        elif ib_local_idx == 4:  # IB-6 (Eq. 13)
            Y_new = (self.omega * Y_h
                     + R_h * self.F1 * (Y_h - Y_r)
                     + R_h * self.F2 * (self.Y_gbest - Y_h))

        elif ib_local_idx == 5:  # IB-10 (Eq. 14)
            Y_new = np.random.uniform(0.1, 1.0, size=self.J)

        else:
            Y_new = np.random.uniform(0.1, 1.0, size=self.J)

        return np.clip(Y_new, 0.01, 10.0)

    def optimize(self) -> dict:
        """Run pop-VaNSAS optimization loop.

        Returns:
            dict with keys: best_vector, best_weights, best_accuracy, history
        """
        print("=" * 60)
        print("pop-VaNSAS Optimization Start")
        print("=" * 60)

        self._init_population()

        for t in range(1, self.L + 1):
            for i in range(self.I):
                # Select IB
                ib_idx = self._select_ib()
                ib_name = self.IB_LABELS[ib_idx]

                # Generate new solution for individual i
                Y_new = self._apply_ib(ib_idx, i)

                # Evaluate fitness
                accuracy = self.fitness_fn(Y_new)

                # Update IB statistics
                self.theta[ib_idx] += 1
                n = self.theta[ib_idx]
                self.gamma_stat[ib_idx] = (
                    self.gamma_stat[ib_idx] * (n - 1) + accuracy
                ) / n

                # Greedy selection: keep better solution
                if accuracy > self.fitness[i]:
                    self.population[i] = Y_new.copy()
                    self.fitness[i] = accuracy

                # Update global best
                if accuracy > self.gbest_accuracy:
                    self.gbest_accuracy = accuracy
                    self.Y_gbest = Y_new.copy()
                    self.tau[ib_idx] += 1
                    print(
                        f"  Iter {t:3d}/{self.L} | ind {i} | {ib_name} | "
                        f"acc={accuracy:.4f} *NEW GLOBAL BEST*"
                    )

            mean_fit = np.mean(self.fitness)
            self.history.append({
                "iteration": t,
                "best_accuracy": self.gbest_accuracy,
                "mean_accuracy": mean_fit,
                "weights": compute_weights(self.Y_gbest).tolist(),
            })
            print(
                f"  Iter {t:3d}/{self.L} | "
                f"gbest={self.gbest_accuracy:.4f} | mean={mean_fit:.4f}"
            )

        best_weights = compute_weights(self.Y_gbest)
        print("=" * 60)
        print(f"pop-VaNSAS Complete | Best accuracy: {self.gbest_accuracy:.4f}")
        print(f"  Optimal weights: {np.round(best_weights, 4)}")
        print("=" * 60)

        return {
            "best_vector": self.Y_gbest.copy(),
            "best_weights": best_weights,
            "best_accuracy": self.gbest_accuracy,
            "history": self.history,
        }
