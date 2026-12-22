"""Английские и закрытые торги. Ставки — условные баллы приоритета."""

import math
import random

from common.allocation import assign, can_assign, empty_state


def get_value(problem, state, owner_id, quota_bonus):
    owner = problem["owners"][owner_id]
    institution_id = owner["institution_id"]
    quota = problem["institutions"][institution_id]["area_quota"]
    remaining_share = max(0, (quota - state["used_area"][institution_id]) / quota)
    # Приоритет выше у человека с большим весом и у ещё не заполнившего квоту института.
    return max(1, round(100 * owner["weight"] * (1 + quota_bonus * remaining_share)))


def english_lot(values, rng, step):
    """Одна квартира: участники по очереди повышают ставку, пока могут."""
    if step <= 0 or any(value < step for value in values.values()):
        raise ValueError("Шаг должен быть положительным и не больше оценки участника.")
    order = list(values)
    rng.shuffle(order)
    price = 0
    winner = None
    history = []
    round_number = 0

    while True:
        round_number += 1
        changed = False
        for owner_id in order:
            # Текущий лидер не повышает собственную ставку.
            if owner_id != winner and price + step <= values[owner_id]:
                price += step
                winner = owner_id
                changed = True
                history.append({
                    "event": "bid", "round": round_number,
                    "owner_id": owner_id, "bid": price, "value": values[owner_id],
                })
        if not changed:
            break

    return winner, price, history, round_number


def first_price_lot(values, shading, rng):
    """Все подают по одной скрытой ставке, победитель платит свою ставку."""
    history = []
    bids = {}
    for owner_id, value in values.items():
        bid = max(1, math.floor(value * shading[owner_id]))
        bids[owner_id] = bid
        history.append({
            "event": "bid", "round": 1,
            "owner_id": owner_id, "bid": bid, "value": value,
        })
    highest = max(bids.values())
    tied = [owner_id for owner_id, bid in bids.items() if bid == highest]
    winner = rng.choice(tied)
    return winner, highest, history, 1


def vickrey_lot(values, rng):
    """Побеждает максимальная ставка, платёж равен второй цене."""
    bids = sorted(values.values(), reverse=True)
    winner = rng.choice([i for i in values if values[i] == bids[0]])
    price = bids[1] if len(bids) > 1 else 1
    history = [{"event": "bid", "round": 1, "owner_id": i, "bid": v, "value": v}
               for i, v in values.items()]
    return winner, price, history, 1


def run_auction(problem, seed, settings, auction_type, keep_history=False):
    if auction_type not in ("english", "first_price", "vickrey"):
        raise ValueError("Неизвестный тип аукциона.")

    # Для всех аукционов одинаковая последовательность квартир при одинаковом seed.
    apartment_ids = list(problem["apartments"])
    random.Random(seed).shuffle(apartment_ids)
    rng = random.Random(seed + 10000)
    # В закрытых торгах участник один раз выбирает долю своей оценки и сохраняет её.
    shading_rng = random.Random(seed + 20000)
    shading = {}
    if auction_type == "first_price":
        shading = {
            owner_id: shading_rng.uniform(settings["shading_min"], settings["shading_max"])
            for owner_id in problem["owners"]
        }
    state = empty_state(problem)
    history = []
    stats = {"candidate_checks": 0, "bids": 0, "rounds": 0, "lots": 0, "total_price": 0}

    for lot, apartment_id in enumerate(apartment_ids, start=1):
        values = {}
        for owner_id in problem["owners"]:
            stats["candidate_checks"] += 1
            if can_assign(problem, state, owner_id, apartment_id):
                values[owner_id] = get_value(problem, state, owner_id, settings["quota_bonus"])

        if not values:
            if keep_history:
                history.append({"event": "skip", "lot": lot, "apartment_id": apartment_id,
                                "reason": "Нет неназначенных допустимых участников с остатком квоты"})
            continue

        if auction_type == "english":
            winner, price, bids, rounds = english_lot(values, rng, settings["bid_step"])
        elif auction_type == "vickrey":
            winner, price, bids, rounds = vickrey_lot(values, rng)
        else:
            winner, price, bids, rounds = first_price_lot(values, shading, rng)

        stats["bids"] += len(bids)
        stats["rounds"] += rounds
        stats["lots"] += 1
        stats["total_price"] += price
        if keep_history:
            history.append({"event": "open", "lot": lot, "apartment_id": apartment_id,
                            "candidates": len(values), "values": values})
            for bid in bids:
                history.append({"lot": lot, "apartment_id": apartment_id, **bid})
            institution_id = problem["owners"][winner]["institution_id"]
            history.append({
                "event": "award", "lot": lot, "apartment_id": apartment_id,
                "owner_id": winner, "institution_id": institution_id,
                "price": price, "value": values[winner],
                "used_area_before": state["used_area"][institution_id],
                "area_quota": problem["institutions"][institution_id]["area_quota"],
            })
        assign(problem, state, winner, apartment_id)

    return state["assignment"], history, stats
