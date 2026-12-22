"""Проверка полных выгрузок, общих таблиц и контрольных повторов."""

import csv
import json
from math import isclose
from pathlib import Path

import numpy as np
import yaml

from common.output import tables
from common.problem import make_problem, metrics
from generate_data import build_data, json_bytes
from lab1.auctions import run_auction
from lab1.greedy import run_greedy
from lab2.subset import subset
from lab4.swarm import Swarm, sphere, rastrigin, rosenbrock
from lab4.tuning import parameter_greedy
from lab6.hyper import METHODS
from reference import reference
from run import file_hashes, load_data

ROOT = Path(__file__).resolve().parent
FULL = ROOT / "results/full"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_table(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.DictReader(stream, delimiter=";"))
    check(len(actual) == len(expected), f"Число строк в {path}")
    for row, correct in zip(actual, expected):
        for key, value in correct.items():
            same = (isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-20)
                    if isinstance(value, float) else row[key] == str(value))
            check(same, f"{path}, {correct['method']}, {key}")


def check_swarm(row):
    name = row["problem"]
    function = {"sphere": sphere, "rastrigin": rastrigin, "rosenbrock": rosenbrock}[name]
    low, high = (-5, 10) if name == "rosenbrock" else (-5.12, 5.12)
    x = np.array(row["best_point"])
    check(x.shape == (10,) and np.all((low <= x) & (x <= high)), "Область поиска")
    check(isclose(float(function(x)), row["score"], rel_tol=1e-10), "Значение функции")
    check(row["evaluations"] == 300030, "Бюджет роя")
    if row["name"] == "aco":
        levels = (x - low) * 49 / (high - low)
        check(np.allclose(levels, levels.round()), "Сетка ACO")
    if row["seed"] == 16 and name == "sphere" and row["name"] == "aco":
        task = {"dim": 10, "lb": low, "ub": high, "f": function}
        point, value, _ = Swarm(task, "aco", 30, 10000, 16).run()
        check(np.allclose(point, x) and isclose(value, row["score"]), "Повтор ACO")


def check_ucb(row):
    used = 1
    gain = 0
    for end, arm, delta, cost, count in row["choices"]:
        check(cost == min(50, 20000 - used) and end == used + cost, "Блок UCB")
        used += cost
        gain += delta
        yield {"seed": row["seed"], "evaluations": end, "method": METHODS[arm],
               "gain": delta, "cost": cost, "improvements": count}
    check(used == 20000 and abs(row["history"][0][1] + gain - row["score"]) < 1e-6, "Итог UCB")
    for i, allocation in enumerate(row["allocation"]):
        selected = [c for c in row["choices"] if c[1] == i]
        check(len(selected) == allocation["calls"] and sum(c[3] for c in selected) == allocation["evaluations"]
              and isclose(sum(c[2] for c in selected), allocation["gain"]), "Распределение UCB")


def main():
    conf = yaml.safe_load((ROOT / "configs/var3.yaml").read_text(encoding="utf-8"))
    data, digest = load_data(ROOT, conf)
    check(json_bytes(build_data(conf, 16)) == (ROOT / "data/var3.json").read_bytes(), "Повтор генерации")
    p = make_problem(data)
    check((p["n"], p["m"]) == (256, 385), "Размеры варианта")
    ref = reference(p)
    hashes = file_hashes(ROOT)
    summary, protocol, counts = [], [], {}
    starts = {}
    for folder in [FULL / f"lab{i}" for i in range(1, 7)] + [ROOT / "results/subset"]:
        b = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        lab = b["lab"]
        small = folder.name == "subset"
        task = subset(data) if small else p
        check(b["hashes"] == hashes and b["data_sha256"] == digest, f"Хеши {folder.name}")
        check(b["mode"] == ("subset" if small else "full"), "Режим запуска")
        table = tables(b)
        check_table(folder / "table.csv", table)
        check(len(table) == [0, 4, 16, 15, 14, 14, 6][lab], f"Число серий ЛР{lab}")
        if lab == 2:
            grid = {f"sa_T{t}_a{a}" for t in (10, 100, 1000) for a in (0.9, 0.95, 0.99)}
            grid.update(f"tabu_k{k}_asp{j}" for k in (5, 10, 20) for j in (0, 1))
            check({r["method"] for r in table} == grid | {"greedy"}, "Сетка ЛР2")
        if not small and lab in (2, 3):
            starts[f"lab{lab}"] = b["best_score"]
        if not small:
            summary.extend({"lab": lab, **r} for r in table if r["problem"] == "apartments")
            check((folder / "plot.png").is_file(), "Нет графика")
        counts[folder.name] = len(b["runs"])
        for group in table:
            seeds = [r["seed"] for r in b["runs"] if r["name"] == group["method"]
                     and r["problem"] == group["problem"]]
            n = 10 if group["problem"] == "apartments" else 30
            check(sorted(seeds) == list(range(16, 16 + n)), f"Повторы {group['method']}")
        for row in b["runs"]:
            name = row["name"]
            check(abs(row["history"][-1][1] - row["score"]) < 1e-6, f"История {name}")
            if row["problem"] != "apartments":
                check_swarm(row)
                continue
            values = metrics(task, row["solution"])
            for key in ("score", "weight_sum", "quota_deviation", "satisfied_count", "violation_count"):
                check(row[key] == values[key], f"{name}, seed {row['seed']}, {key}")
            if not small:
                check(row["score"] <= ref["upper_bound"], "Нарушена верхняя граница")
            if lab == 1 and row["seed"] == 16:
                x = run_greedy(p, 16)[0] if name == "greedy" else run_auction(p, 16, b["config"], name)[0]
                check(x == row["solution"], f"Повтор {name}")
            if name == "pso_tuning":
                check(len(row["theta"]) == 3 and parameter_greedy(p, row["theta"]) == row["solution"], "PSO")
            if lab == 5:
                start = starts[name.split("_")[0]]
                check(abs(row["history"][0][1] - start) < 1e-6 and row["score"] >= start, "Старт ЛР5")
                check(row["local_gain"] >= -1e-10, "Локальное ухудшение")
            if name == "ucb":
                protocol.extend(check_ucb(row))
            expected = [0, 1, 50001, 6000, 210, 6000, 20000][lab]
            if name == "greedy" and lab != 6:
                expected = 1
            cost = row["evaluations"]
            check((0 < cost <= expected) if lab == 5 else cost == expected, f"Бюджет {name}")
        check(metrics(task, b["best_solution"])["score"] == b["best_score"]
              == max(r["score"] for r in b["runs"] if r["problem"] == "apartments"), "Лучший план")

    check_table(FULL / "summary.csv", summary)
    lines = (FULL / "lab6/protocol.jsonl").read_text(encoding="utf-8").splitlines()
    check(protocol == [json.loads(s) for s in lines], "Содержание протокола UCB")
    result = {"ok": True, "data_sha256": digest, "hashes": hashes, "runs": counts,
              "summary_rows": len(summary), "protocol_rows": len(lines), "reference": ref}
    (FULL / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Проверено {sum(counts.values())} запусков и {len(summary)} строк сводки. Максимум F = {ref['upper_bound']}")


if __name__ == "__main__":
    main()
