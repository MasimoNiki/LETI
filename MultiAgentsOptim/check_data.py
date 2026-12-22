"""Проверка входных данных. Проверка готового распределения появится в ЛР1."""

import math
from collections import Counter

from generate_data import is_suitable, make_apartments, make_institutions


def check_data(data, config):
    errors = []
    apartments = data["apartments"]
    institutions = data["institutions"]
    owners = data["owners"]

    if data["metadata"]["config"] != config:
        errors.append("Конфигурация отличается от записанной в наборе данных.")
    if data["metadata"]["variant"] != config["variant"]:
        errors.append("Неверный номер варианта.")
    if data["metadata"]["student_number"] != config["student_number"]:
        errors.append("Неверный номер студента.")
    if apartments != make_apartments(config):
        errors.append("Фонд не соответствует этажам, площадям или нумерации из конфигурации.")
    if institutions != make_institutions(config):
        errors.append("Институты, квоты или лимиты отличаются от расчёта по конфигурации.")
    if len(owners) != config["owners"]["count"]:
        errors.append("Неверное количество претендентов.")
    if [o["id"] for o in owners] != list(range(len(owners))):
        errors.append("Номера претендентов должны идти подряд с нуля.")

    actual_area = sum(a["area"] for a in apartments)
    if data["metadata"]["actual_total_area"] != actual_area:
        errors.append("Фактическая площадь в metadata посчитана неверно.")
    quota_area = config["quotas"]["total_area"]
    if data["metadata"]["quota_total_area"] != quota_area:
        errors.append("База расчёта квот отличается от конфигурации.")
    if not math.isclose(sum(i["area_quota"] for i in institutions), quota_area, abs_tol=0.00001):
        errors.append("Сумма квот не совпадает с R.")

    institute_ids = {i["id"] for i in institutions}
    owner_counts = Counter(o["institution_id"] for o in owners)
    for institution in institutions:
        if owner_counts[institution["id"]] != institution["applicant_count"]:
            errors.append(f"Неверное число заявок у института {institution['id']}.")

    settings = config["owners"]
    weights = dict(zip(settings["statuses"], settings["status_weights"]))
    all_buildings = set(range(1, config["fund"]["buildings"] + 1))
    first_floor = config["fund"]["first_residential_floor"]
    last_floor = config["fund"]["floors"]

    for owner in owners:
        prefix = f"Претендент {owner['id']}: "
        if owner["institution_id"] not in institute_ids:
            errors.append(prefix + "неизвестный институт.")
        if owner["status"] not in weights or owner["weight"] != weights.get(owner["status"]):
            errors.append(prefix + "неверный статус или вес.")
        if owner["rooms"] not in settings["room_values"]:
            errors.append(prefix + "неверное число комнат.")

        buildings = owner["allowed_buildings"]
        if (len(buildings) != len(set(buildings)) or not set(buildings) <= all_buildings
                or len(buildings) not in [settings["preferred_buildings_count"], len(all_buildings)]):
            errors.append(prefix + "неверный список подъездов.")
        low, high = owner["min_floor"], owner["max_floor"]
        if not first_floor <= low <= high <= last_floor:
            errors.append(prefix + "этажи выходят за допустимые границы.")
        if (low, high) != (first_floor, last_floor):
            if not settings["floor_range_length"][0] <= high - low + 1 <= settings["floor_range_length"][1]:
                errors.append(prefix + "неверная длина диапазона этажей.")

        expected = [a["id"] for a in apartments if is_suitable(owner, a)]
        if owner["allowed_apartment_ids"] != expected:
            errors.append(prefix + "список допустимых квартир не соответствует пожеланиям.")
        if not expected:
            errors.append(prefix + "нет ни одной подходящей квартиры.")

    return errors
