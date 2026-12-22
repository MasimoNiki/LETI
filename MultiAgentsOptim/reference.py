"""Независимая верхняя граница и пример её достижения на варианте 3."""

import random

from common.problem import metrics


def reference(problem):
    rng = random.Random(16)
    match = {}  # квартира -> владелец
    choices = {}

    def place(person, seen):
        # Если квартира занята, пробуем переселить её владельца.
        for flat in choices[person]:
            if flat in seen:
                continue
            seen.add(flat)
            if flat not in match or place(match[flat], seen):
                match[flat] = person
                return True
        return False

    parts = []
    for rooms in (1, 2, 3):
        owners = [o for o in problem["owners"].values() if o["rooms"] == rooms]
        flats = [a for a in problem["apartments"].values() if a["rooms"] == rooms]
        n = min(len(owners), len(flats))
        owners.sort(key=lambda o: -o["weight"])
        rng.shuffle(flats)  # фиксируем порядок при равенстве площадей
        flats.sort(key=lambda a: -a["area"])
        parts.append({"rooms": rooms, "count": n,
                      "weight": round(sum(o["weight"] for o in owners[:n]), 6),
                      "area": sum(a["area"] for a in flats[:n])})
        selected = {a["id"] for a in flats[:n]}
        for owner in owners[:n]:
            i = owner["id"]
            choices[i] = sorted(selected & problem["allowed"][i])
            if not place(i, set()):
                raise ValueError("Для этого набора достижимость границы не подтверждена")

    x = [-1] * problem["n"]
    for flat, person in match.items():
        x[person] = flat
    weight = sum(r["weight"] for r in parts)
    area = sum(r["area"] for r in parts)
    bound = round(weight - problem["quota_penalty"] * (sum(problem["quotas"]) - area), 6)
    result = metrics(problem, x)
    if result["score"] != bound:
        raise ValueError("План не достиг верхней границы")
    return {"upper_bound": float(bound), "parts": parts, "solution": x, **result}
