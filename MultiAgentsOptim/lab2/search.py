"""Поиск с запретами и имитация отжига. Оба используют одну окрестность."""

import math
import random

from common.problem import random_neighbor


def temperature_unit(problem, start):
    """Средний положительный прирост F у переездов в свободное жильё."""
    taken = set(start)
    sizes = problem["area_list"]
    gains = []
    for i, old in enumerate(start):
        for a in problem["allowed"][i] - taken:
            gain = problem["quota_penalty"] * (sizes[a] - sizes[old])
            if old == -1:
                gain += problem["weights"][i]
            if gain > 0:
                gains.append(float(gain))
    return sum(gains) / len(gains) if gains else 0.001


def anneal(problem, start, meter, seed, temperature=100, cooling=0.95,
           trials=5, callback=None, period=100):
    rng = random.Random(seed)
    current = list(start)
    current_score = meter.evaluate(current)
    unit = temperature_unit(problem, start)
    temperature *= unit
    step = 0
    while meter.used < meter.limit:
        step += 1
        for _ in range(trials):
            if meter.used >= meter.limit:
                break
            candidate = random_neighbor(problem, current, rng)
            if candidate is None:
                # Для пустой окрестности завершаемся, а не зависаем.
                return meter.result()
            y, _ = candidate
            value = meter.evaluate(y)
            delta = value - current_score
            if delta >= 0 or rng.random() < math.exp(max(-745, delta / max(temperature, 1e-12))):
                current, current_score = y, value
        temperature = max(1e-12, temperature * cooling)
        if callback and step % period == 0 and meter.used < meter.limit:
            current, current_score = callback(meter.best, meter, rng)
    result = meter.result()
    result["temperature_unit"] = unit
    return result


def tabu(problem, start, meter, seed, tenure=10, aspiration=True,
         trials=5, callback=None, period=100):
    rng = random.Random(seed)
    current = list(start)
    meter.evaluate(current)
    forbidden = {}
    step = 0
    while meter.used < meter.limit:
        step += 1
        chosen = None
        best_allowed = -math.inf
        reference = meter.best_score
        for _ in range(trials):
            if meter.used >= meter.limit:
                break
            candidate = random_neighbor(problem, current, rng)
            if candidate is None:
                return meter.result()
            y, changes = candidate
            is_tabu = any(forbidden.get((i, new), 0) > step for i, old, new in changes)
            threshold = reference if aspiration else math.inf
            value = meter.evaluate(y, threshold if is_tabu else -math.inf)
            if (not is_tabu or value > threshold) and value > best_allowed:
                chosen, best_allowed = candidate, value
        if chosen:
            current, changes = chosen
            for i, old, new in changes:
                forbidden[i, old] = step + tenure + 1
        # Удаляем устаревшие запреты, чтобы словарь не рос бесконечно.
        forbidden = {key: expiry for key, expiry in forbidden.items() if expiry > step}
        if callback and step % period == 0 and meter.used < meter.limit:
            current, _ = callback(meter.best, meter, rng)
            forbidden.clear()
    return meter.result()
