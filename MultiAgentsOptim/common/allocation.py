"""Состояние распределения и единая оценка для всех алгоритмов."""


def prepare_problem(data):
    # Словари позволяют находить объекты по id, а не перебирать весь список.
    return {
        "owners": {o["id"]: o for o in data["owners"]},
        "apartments": {a["id"]: a for a in data["apartments"]},
        "institutions": {i["id"]: i for i in data["institutions"]},
        "allowed": {o["id"]: set(o["allowed_apartment_ids"]) for o in data["owners"]},
    }


def empty_state(problem):
    return {
        "assignment": [-1] * len(problem["owners"]),
        "taken": set(),
        "used_area": {i: 0 for i in problem["institutions"]},
        "used_count": {i: 0 for i in problem["institutions"]},
    }


def can_assign(problem, state, owner_id, apartment_id):
    if state["assignment"][owner_id] != -1 or apartment_id in state["taken"]:
        return False
    if apartment_id not in problem["allowed"][owner_id]:
        return False

    owner = problem["owners"][owner_id]
    apartment = problem["apartments"][apartment_id]
    institution_id = owner["institution_id"]
    institution = problem["institutions"][institution_id]
    return (
        state["used_count"][institution_id] < institution["apartment_limit"]
        and state["used_area"][institution_id] + apartment["area"] <= institution["area_quota"] + 1e-6
    )


def assign(problem, state, owner_id, apartment_id):
    institution_id = problem["owners"][owner_id]["institution_id"]
    state["assignment"][owner_id] = apartment_id
    state["taken"].add(apartment_id)
    state["used_area"][institution_id] += problem["apartments"][apartment_id]["area"]
    state["used_count"][institution_id] += 1


def evaluate(problem, assignment, quota_penalty=0.001, violation_penalty=1000):
    """Проверяем готовый ответ заново, не доверяя счётчикам алгоритма."""
    violations = {
        "wrong_length": int(len(assignment) != len(problem["owners"])),
        "unknown_apartment": 0,
        "duplicate_apartment": 0,
        "preferences": 0,
        "area_quota": 0,
        "apartment_limit": 0,
    }
    used_area = {i: 0 for i in problem["institutions"]}
    used_count = {i: 0 for i in problem["institutions"]}
    taken = set()
    assigned_count = 0
    satisfied_count = 0
    weight_sum = 0

    for owner_id, owner in problem["owners"].items():
        if owner_id >= len(assignment):
            continue
        apartment_id = assignment[owner_id]
        if apartment_id == -1:
            continue
        if type(apartment_id) is not int or apartment_id not in problem["apartments"]:
            violations["unknown_apartment"] += 1
            continue

        apartment = problem["apartments"][apartment_id]
        if apartment_id in taken:
            violations["duplicate_apartment"] += 1
        taken.add(apartment_id)
        institution_id = owner["institution_id"]
        used_area[institution_id] += apartment["area"]
        used_count[institution_id] += 1
        assigned_count += 1

        # Проверяем сами поля пожеланий, а не сохранённый список допустимых id.
        suitable = (
            owner["rooms"] == apartment["rooms"]
            and apartment["building"] in owner["allowed_buildings"]
            and owner["min_floor"] <= apartment["floor"] <= owner["max_floor"]
        )
        if suitable:
            satisfied_count += 1
            weight_sum += owner["weight"]
        else:
            violations["preferences"] += 1

    institutions = []
    deviation = 0
    for institution_id, institution in problem["institutions"].items():
        area = used_area[institution_id]
        count = used_count[institution_id]
        difference = area - institution["area_quota"]
        deviation += abs(difference)
        violations["area_quota"] += int(difference > 1e-6)
        violations["apartment_limit"] += int(count > institution["apartment_limit"])
        institutions.append({
            "institution_id": institution_id,
            "name": institution["name"],
            "assigned_count": count,
            "apartment_limit": institution["apartment_limit"],
            "used_area": area,
            "area_quota": institution["area_quota"],
            "deviation": difference,
            "quota_fill": area / institution["area_quota"],
        })

    violation_count = sum(violations.values())
    return {
        "assigned_count": assigned_count,
        "satisfied_count": satisfied_count,
        "unassigned_count": len(problem["owners"]) - assigned_count,
        "weight_sum": round(weight_sum, 6),
        "quota_deviation": round(deviation, 6),
        "score": round(weight_sum - quota_penalty * deviation - violation_penalty * violation_count, 6),
        "violation_count": violation_count,
        "violations": violations,
        "institutions": institutions,
    }
