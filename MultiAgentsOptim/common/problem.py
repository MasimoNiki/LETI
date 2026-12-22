"""Общая квартирная задача. Решение x[i] = квартира человека i, -1 = отказ."""

import math

import numpy as np

from common.allocation import evaluate, prepare_problem


def make_problem(data):
    problem = prepare_problem(data)
    n, m = len(data["owners"]), len(data["apartments"])
    owners = [problem["owners"][i] for i in range(n)]
    flats = [problem["apartments"][i] for i in range(m)]
    institutions = list(problem["institutions"].values())
    positions = {item["id"]: i for i, item in enumerate(institutions)}
    allowed = np.zeros((n, m + 1), dtype=bool)
    for i in range(n):
        allowed[i, owners[i]["allowed_apartment_ids"]] = True
    problem.update({
        "n": n, "m": m, "allowed_matrix": allowed,
        "areas": np.array([a["area"] for a in flats] + [0.0]),
        "weights": np.array([o["weight"] for o in owners]),
        "inst_index": np.array([positions[o["institution_id"]] for o in owners]),
        "quotas": np.array([item["area_quota"] for item in institutions]),
        "limits": np.array([item["apartment_limit"] for item in institutions]),
        "quota_penalty": 0.001, "violation_penalty": 1000.0,
    })
    problem["choices"] = [sorted(problem["allowed"][i]) for i in range(n)]
    problem["moves"] = [options + [-1] for options in problem["choices"]]
    problem["active"] = [i for i in range(n) if problem["choices"][i]]
    problem["priority"] = sorted(range(n), key=lambda i: -owners[i]["weight"])
    problem["area_list"] = problem["areas"].tolist()
    problem["inst_list"] = problem["inst_index"].tolist()
    return problem


def fitness(problem, x):
    """Та же формула, что в независимой проверке; массивы ускоряют много прогонов."""
    x = np.asarray(x, dtype=int)
    assigned = x >= 0
    index = np.where(assigned, x, problem["m"])
    suitable = problem["allowed_matrix"][np.arange(problem["n"]), index] & assigned
    counts = np.bincount(x[assigned], minlength=problem["m"])
    used_area = np.bincount(problem["inst_index"], weights=problem["areas"][index],
                            minlength=len(problem["quotas"]))
    used_count = np.bincount(problem["inst_index"], weights=assigned.astype(int),
                             minlength=len(problem["quotas"]))
    violations = (np.maximum(counts - 1, 0).sum() + (assigned & ~suitable).sum()
                  + (used_area > problem["quotas"] + 1e-6).sum()
                  + (used_count > problem["limits"]).sum())
    return float(problem["weights"][suitable].sum()
                 - problem["quota_penalty"] * np.abs(used_area - problem["quotas"]).sum()
                 - problem["violation_penalty"] * violations)


def metrics(problem, x):
    result = evaluate(problem, list(map(int, x)), problem["quota_penalty"], problem["violation_penalty"])
    if result["violation_count"]:
        raise ValueError(f"Недопустимый итоговый ответ: {result['violations']}")
    return result


class Budget:
    """Простой счётчик: больше limit оценок F сделать нельзя."""

    def __init__(self, problem, limit):
        if limit < 1:
            raise ValueError("Бюджет должен быть положительным")
        self.problem, self.limit = problem, int(limit)
        self.used = 0
        self.best_score = -math.inf
        self.best = None
        self.history = []
        self.improvements = 0

    def evaluate(self, x, threshold=-math.inf):
        if self.used >= self.limit:
            raise RuntimeError("Исчерпан бюджет оценок")
        value = fitness(self.problem, x)
        self.used += 1
        if value > self.best_score + 1e-10 and value > threshold:
            if self.best is not None:
                self.improvements += 1
            self.best_score, self.best = value, list(map(int, x))
        if self.used == 1 or self.used % max(1, self.limit // 100) == 0:
            self.history.append([self.used, self.best_score])
        return value

    def result(self):
        if not self.history or self.history[-1][0] != self.used:
            self.history.append([self.used, self.best_score])
        return {"solution": self.best, "score": self.best_score,
                "evaluations": self.used, "improvements": self.improvements, "history": self.history}


def repair(problem, x, rng, fill=True):
    """Убираем конфликты; при fill=True достраиваем свободными допустимыми квартирами."""
    answer = [-1] * problem["n"]
    taken = set()
    sizes = problem["area_list"]
    remaining = problem["quotas"].tolist()
    limits = problem["limits"].tolist()
    for i in problem["priority"]:
        inst = problem["inst_list"][i]
        if limits[inst] == 0:
            continue
        a = x[i]
        if a in taken or a not in problem["allowed"][i] or sizes[a] > remaining[inst] + 1e-6:
            if not fill:
                continue
            free = problem["allowed"][i] - taken
            options = [j for j in sorted(free) if sizes[j] <= remaining[inst] + 1e-6]
            if not options:
                continue
            a = rng.choice(options)
        answer[i] = a
        taken.add(a)
        remaining[inst] -= sizes[a]
        limits[inst] -= 1
    return answer


def random_solution(problem, rng):
    return repair(problem, [-1] * problem["n"], rng)


def move(problem, x, owner, apartment, same_institution=False):
    """Переезд в свободную квартиру или обмен; возвращаем также обратные ходы для tabu."""
    if x[owner] == apartment:
        return None
    y = list(x)
    changes = [(owner, x[owner], apartment)]
    if apartment >= 0 and apartment in x:
        other = x.index(apartment)
        if same_institution and problem["inst_index"][owner] != problem["inst_index"][other]:
            return None
        y[other] = x[owner]
        changes.append((other, x[other], x[owner]))
    y[owner] = apartment
    return y, changes


def random_neighbor(problem, x, rng):
    if not problem["active"]:
        return None
    owner = rng.choice(problem["active"])
    choices = problem["moves"][owner]
    if len(choices) == 1 and x[owner] == -1:
        return None
    a = rng.choice(choices)
    while a == x[owner]:
        a = rng.choice(choices)
    return move(problem, x, owner, a)
