"""Генерация квартир, институтов и обезличенных претендентов."""

import csv
import hashlib
import io
import json
import random
from collections import Counter


def make_apartments(config):
    fund = config["fund"]
    apartments = []

    for building in range(1, fund["buildings"] + 1):
        ordinary = building <= fund["ordinary_buildings"]
        areas = fund["ordinary_areas"] if ordinary else fund["elite_areas"]

        for floor in range(fund["first_residential_floor"], fund["floors"] + 1):
            for column, rooms in enumerate(fund["rooms"]):
                area = areas[column]
                if building == fund["corner_building"] and column == fund["corner_column"]:
                    area = fund["corner_area"]

                apartments.append({
                    "id": len(apartments),
                    "building": building,
                    "building_type": "ordinary" if ordinary else "elite",
                    "floor": floor,
                    "column": column,
                    "rooms": rooms,
                    "area": area,
                })

    return apartments


def make_institutions(config):
    source = config["quotas"]["institutions"]
    total_staff = sum(item["staff"] for item in source)
    owner_count = config["owners"]["count"]

    # Сначала берём целые части долей, остаток отдаём наибольшим остаткам.
    counts = [owner_count * item["staff"] // total_staff for item in source]
    remainders = [owner_count * item["staff"] % total_staff for item in source]
    order = sorted(range(len(source)), key=lambda i: remainders[i], reverse=True)
    for i in order[:owner_count - sum(counts)]:
        counts[i] += 1

    institutions = []
    for i, item in enumerate(source):
        numerator = owner_count * item["staff"]
        institutions.append({
            "id": i + 1,
            "name": item["name"],
            "staff": item["staff"],
            "area_quota": round(config["quotas"]["total_area"] * item["staff"] / total_staff, 6),
            # Целочисленная запись округления доли вверх.
            "apartment_limit": (numerator + total_staff - 1) // total_staff,
            "applicant_count": counts[i],
        })

    return institutions


def is_suitable(owner, apartment):
    return (
        apartment["rooms"] == owner["rooms"]
        and apartment["building"] in owner["allowed_buildings"]
        and owner["min_floor"] <= apartment["floor"] <= owner["max_floor"]
    )


def make_owners(config, apartments, institutions, rng):
    settings = config["owners"]
    fund = config["fund"]
    all_buildings = list(range(1, fund["buildings"] + 1))
    owners = []

    for institution in institutions:
        for _ in range(institution["applicant_count"]):
            rooms = rng.choices(settings["room_values"], weights=settings["room_weights"])[0]
            status_index = rng.choices(
                range(len(settings["statuses"])), weights=settings["status_probabilities"]
            )[0]

            if rng.random() < settings["restricted_buildings_probability"]:
                buildings = sorted(rng.sample(all_buildings, settings["preferred_buildings_count"]))
            else:
                buildings = all_buildings.copy()

            min_floor = fund["first_residential_floor"]
            max_floor = fund["floors"]
            if rng.random() >= settings["any_floor_probability"]:
                length = rng.randint(*settings["floor_range_length"])
                min_floor = rng.randint(min_floor, max_floor - length + 1)
                max_floor = min_floor + length - 1

            owner = {
                "institution_id": institution["id"],
                "status": settings["statuses"][status_index],
                "weight": settings["status_weights"][status_index],
                "rooms": rooms,
                "allowed_buildings": buildings,
                "min_floor": min_floor,
                "max_floor": max_floor,
            }
            owner["allowed_apartment_ids"] = [
                a["id"] for a in apartments if is_suitable(owner, a)
            ]
            owners.append(owner)

    rng.shuffle(owners)
    for i, owner in enumerate(owners):
        owner["id"] = i
    return owners


def build_data(config, seed):
    rng = random.Random(seed)
    apartments = make_apartments(config)
    institutions = make_institutions(config)
    owners = make_owners(config, apartments, institutions, rng)

    return {
        "metadata": {
            "schema_version": 1,
            "track": "A",
            "variant": config["variant"],
            "student_number": config["student_number"],
            "seed": seed,
            "quota_total_area": config["quotas"]["total_area"],
            "actual_total_area": sum(a["area"] for a in apartments),
            "data_type": "synthetic",
            "config": config,
        },
        "apartments": apartments,
        "institutions": institutions,
        "owners": owners,
    }


def json_bytes(data):
    # Пишем байты с LF, чтобы Windows не меняла переводы строк и SHA-256.
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_csv(path, rows):
    # UTF-8 с BOM и ; удобно открываются в русской версии Excel.
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), delimiter=";", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(table.getvalue().encode("utf-8-sig"))


def describe_data(data):
    apartments = data["apartments"]
    owners = data["owners"]
    lines = [
        "# Паспорт набора данных",
        "",
        f"Трек A. Вариант {data['metadata']['variant']}. Seed {data['metadata']['seed']}.",
        "",
        f"Квартир: {len(apartments)}. Претендентов: {len(owners)}. Институтов: {len(data['institutions'])}.",
        f"Фактическая площадь: {data['metadata']['actual_total_area']} м².",
        f"База расчёта квот R: {data['metadata']['quota_total_area']} м².",
        "",
        "Это синтетические данные. Назначение квартир ещё не выполнялось.",
        "Наличие допустимых квартир у каждого человека не гарантирует совместную выполнимость всех заявок.",
        "",
        "| Институт | Ставок | Заявок | Лимит квартир | Квота, м² |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in data["institutions"]:
        lines.append(
            f"| {item['name']} | {item['staff']} | {item['applicant_count']} | "
            f"{item['apartment_limit']} | {item['area_quota']:.6f} |"
        )

    supply = Counter(a["rooms"] for a in apartments)
    demand = Counter(o["rooms"] for o in owners)
    lines += ["", "| Комнат | Квартир | Заявок |", "|---|---:|---:|"]
    for rooms in sorted(supply):
        lines.append(f"| {rooms} | {supply[rooms]} | {demand[rooms]} |")

    counts = [len(o["allowed_apartment_ids"]) for o in owners]
    lines += [
        "",
        f"Допустимых квартир на претендента: минимум {min(counts)}, максимум {max(counts)}, "
        f"среднее {sum(counts) / len(counts):.2f}.",
        "",
        "SHA-256 основного JSON:",
        f"`{hashlib.sha256(json_bytes(data)).hexdigest()}`",
        "",
        "Правила и допущения: docs/model_notes.md. CSV — копии для просмотра; алгоритмы читают JSON.",
    ]
    return "\n".join(lines) + "\n"


def save_data(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(data)
    name = f"var{data['metadata']['variant']}"
    (folder / f"{name}.json").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (folder / f"{name}.sha256").write_bytes(f"{digest}  {name}.json\n".encode("utf-8"))
    write_csv(folder / "apartments.csv", data["apartments"])
    write_csv(folder / "institutions.csv", data["institutions"])

    rows = []
    for owner in data["owners"]:
        row = {key: value for key, value in owner.items() if key != "allowed_apartment_ids"}
        row["allowed_buildings"] = ",".join(map(str, owner["allowed_buildings"]))
        row["allowed_apartment_count"] = len(owner["allowed_apartment_ids"])
        rows.append(row)
    write_csv(folder / "owners.csv", rows)
    (folder / "summary.md").write_bytes(describe_data(data).encode("utf-8"))
