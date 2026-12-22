"""Рой подбирает параметры жадного решателя, а внешняя оценка F остаётся общей."""

import numpy as np


def parameter_greedy(problem, theta):
    lam, mu, status_scale = theta
    # При отсутствии превышений квоты её вклад в прирост равен lambda*area.
    maximum_areas = [max(problem["areas"][list(problem["allowed"][i])], default=0)
                     for i in range(problem["n"])]
    # Большой mu даёт преимущество людям с узким выбором.
    scarcity = [1 / max(1, len(a)) for a in problem["choices"]]
    order = sorted(range(problem["n"]),
                   key=lambda i: -(status_scale * problem["weights"][i] + lam * maximum_areas[i] / 100
                                    + mu * scarcity[i]))
    x = [-1] * problem["n"]
    free = np.ones(problem["m"], dtype=bool)
    used_area = np.zeros(len(problem["quotas"]))
    used_count = np.zeros(len(problem["quotas"]))
    for i in order:
        inst = problem["inst_index"][i]
        if used_count[inst] >= problem["limits"][inst]:
            continue
        possible = free & (used_area[inst] + problem["areas"][:-1] <= problem["quotas"][inst] + 1e-6)
        if not possible.any():
            continue
        gains = (status_scale * problem["weights"][i] + lam * problem["areas"][:-1] / 100
                 - mu * (~problem["allowed_matrix"][i, :-1]))
        gains = np.where(possible, gains, -np.inf)
        apartment = int(np.argmax(gains))
        if gains[apartment] > 0:
            x[i] = apartment
            free[apartment] = False
            used_area[inst] += problem["areas"][apartment]
            used_count[inst] += 1
    return x
