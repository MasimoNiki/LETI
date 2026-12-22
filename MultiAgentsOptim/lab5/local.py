"""Локальный поиск. Принимаются только строгие улучшения."""

from common.problem import move


def neighbors(problem, x, rng):
    # Для свободных квартир одной площади прирост одинаков.
    # Оставляем по одному представителю, чтобы успеть проверить всю окрестность.
    taken = set(x)
    moves = []
    inst = problem["inst_list"]
    sizes = problem["area_list"]
    for i, old in enumerate(x):
        by_area = {}
        for a in problem["allowed"][i] - taken:
            if old == -1 or sizes[a] != sizes[old]:
                by_area[sizes[a]] = a
        moves.extend((i, a) for a in by_area.values())
        if old == -1:
            # Передача внутри института. Обмен двух заселённых не меняет F.
            for j, a in enumerate(x):
                if inst[i] == inst[j] and a in problem["allowed"][i]:
                    moves.append((i, a))
    rng.shuffle(moves)
    return moves


def local_search(problem, start, meter, rng, method="first", max_evaluations=None):
    if method not in ("best", "first", "random"):
        raise ValueError("Локальный метод должен быть best, first или random")
    stop = meter.limit
    if max_evaluations is not None:
        stop = min(stop, meter.used + max_evaluations)
    if meter.used >= stop:
        return list(start), meter.best_score

    current = list(start)
    score = meter.evaluate(current)
    moves = neighbors(problem, current, rng)
    while moves and meter.used < stop:
        if method == "best" and len(moves) > stop - meter.used:
            break
        chosen, best = None, score
        candidates = [rng.choice(moves)] if method == "random" else moves
        for i, a in candidates:
            if meter.used >= stop:
                break
            y, _ = move(problem, current, i, a, same_institution=True)
            value = meter.evaluate(y)
            if value > best + 1e-10:
                chosen, best = y, value
                if method == "first":
                    break
        if chosen is not None:
            current, score = chosen, best
            moves = neighbors(problem, current, rng)
        elif method != "random":
            break
    return current, score
