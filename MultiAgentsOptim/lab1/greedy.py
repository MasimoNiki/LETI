"""Жадная базовая линия: сначала более приоритетные претенденты."""

import random

from common.allocation import assign, can_assign, empty_state


def run_greedy(problem, seed):
    rng = random.Random(seed)
    apartment_ids = list(problem["apartments"])
    rng.shuffle(apartment_ids)
    owner_ids = list(problem["owners"])
    rng.shuffle(owner_ids)
    # При равном весе раньше рассматриваем человека с меньшим выбором.
    owner_ids.sort(key=lambda i: (-problem["owners"][i]["weight"], len(problem["allowed"][i])))

    state = empty_state(problem)
    checks = 0
    for owner_id in owner_ids:
        for apartment_id in apartment_ids:
            checks += 1
            if can_assign(problem, state, owner_id, apartment_id):
                assign(problem, state, owner_id, apartment_id)
                break

    return state["assignment"], [], {
        "candidate_checks": checks,
        "bids": 0,
        "rounds": 0,
        "lots": 0,
    }
