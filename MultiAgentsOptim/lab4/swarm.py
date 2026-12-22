"""Четыре роевых метода. Готовые библиотеки оптимизации не используются."""

import numpy as np


def sphere(x):
    return np.sum(x * x, axis=-1)


def rastrigin(x):
    return 10 * x.shape[-1] + np.sum(x * x - 10 * np.cos(2 * np.pi * x), axis=-1)


def rosenbrock(x):
    return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2, axis=-1)


class Swarm:
    """Единый интерфейс из методички: run() -> best_x, best_f, history."""

    def __init__(self, problem, method="pso", pop=30, iters=10000, seed=16):
        if method not in ("pso", "aco", "gwo", "gsa") or pop < 3 or iters < 1:
            raise ValueError("Неизвестный метод, pop < 3 или iters < 1")
        self.problem, self.method = problem, method
        self.pop, self.iters, self.seed = pop, iters, seed
        self.evaluations = 0

    def run(self):
        problem = self.problem
        rng = np.random.default_rng(self.seed)
        low = np.broadcast_to(problem["lb"], (problem["dim"],))
        high = np.broadcast_to(problem["ub"], (problem["dim"],))
        speed_limit = 0.2 * (high - low)
        x = rng.uniform(low, high, (self.pop, problem["dim"]))
        if self.method == "aco":
            x = low + rng.integers(0, 50, x.shape) * (high - low) / 49
        if "initial" in problem:
            x[0] = problem["initial"]
        speed = np.zeros_like(x)
        values = problem["f"](x)
        self.evaluations = self.pop
        best_index = np.argmin(values)
        best_x, best_f = x[best_index].copy(), float(values[best_index])
        personal_x, personal_f = x.copy(), values.copy()
        pheromone = np.ones((problem["dim"], 50))
        history = [[self.evaluations, best_f]]

        for iteration in range(self.iters):
            progress = iteration / max(1, self.iters - 1)
            if self.method == "pso":
                inertia = 0.9 - 0.5 * progress
                speed = (inertia * speed + 2 * rng.random(x.shape) * (personal_x - x)
                         + 2 * rng.random(x.shape) * (best_x - x))
                speed = np.clip(speed, -speed_limit, speed_limit)
                x = np.clip(x + speed, low, high)

            elif self.method == "gwo":
                leaders = x[np.argsort(values)[:3]]
                a = 2 * (1 - progress)
                A = a * (2 * rng.random((3, *x.shape)) - 1)
                C = 2 * rng.random((3, *x.shape))
                proposals = leaders[:, None, :] - A * np.abs(C * leaders[:, None, :] - x)
                x = np.clip(proposals.mean(axis=0), low, high)

            elif self.method == "gsa":
                spread = values.max() - values.min()
                masses = ((values.max() - values) / spread if spread > 1e-12
                          else np.ones(self.pop))
                masses = masses / max(masses.sum(), 1e-12)
                difference = x[None, :, :] - x[:, None, :]
                distance = np.linalg.norm(difference, axis=2)
                np.fill_diagonal(distance, np.inf)
                G = 100 * np.exp(-20 * progress)
                # F_ij = G*m_i*m_j/r², a_i = F_i/m_i; difference/r задаёт направление.
                coefficients = G * rng.random((self.pop, self.pop)) * masses[None, :] / (distance ** 3 + 1e-12)
                acceleration = (coefficients[:, :, None] * difference).sum(axis=1)
                speed = rng.random(x.shape) * speed + acceleration
                speed = np.clip(speed, -speed_limit, speed_limit)
                x = np.clip(x + speed, low, high)

            else:  # ACO: 50 дискретных уровней каждой непрерывной координаты.
                # Для каждой координаты выбираем уровень по накопленным весам.
                cumulative = pheromone.cumsum(axis=1)
                draw = rng.random(x.shape) * cumulative[:, -1]
                levels = (draw[:, :, None] > cumulative).sum(axis=2)
                x = low + levels * (high - low) / 49

            values = np.asarray(problem["f"](x), dtype=float)
            self.evaluations += self.pop
            improved = values < personal_f
            personal_x[improved], personal_f[improved] = x[improved], values[improved]
            best_index = np.argmin(values)
            if values[best_index] < best_f:
                best_x, best_f = x[best_index].copy(), float(values[best_index])

            if self.method == "aco":
                pheromone = np.maximum(pheromone * 0.8, 1e-6)
                elite = np.argsort(values)[:3]
                for rank, ant in enumerate(elite):
                    pheromone[np.arange(problem["dim"]), levels[ant]] += (3 - rank) / 3

            if iteration % max(1, self.iters // 100) == 0 or iteration == self.iters - 1:
                history.append([self.evaluations, best_f])
        return best_x, best_f, history
