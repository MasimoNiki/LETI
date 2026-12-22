"""Три основных файла на работу; у ЛР6 ещё обязательный протокол JSONL."""

import csv
import io
import json
import statistics



from common.problem import metrics


def add_result(bundle, name, seed, result, seconds, problem):
    values = metrics(problem, result["solution"])
    if abs(result["score"] - values["score"]) > 1e-6:
        raise ValueError(f"Оценка {name} не совпала с независимой проверкой")
    row = {"solution": list(map(int, result["solution"])), "name": name, "seed": seed, "problem": "apartments", "seconds": seconds,
           "evaluations": result["evaluations"], **values}
    row.pop("institutions")
    row.pop("violations")
    row.update({key: value for key, value in result.items() if key not in ("solution", "score", "evaluations")})
    bundle["runs"].append(row)
    if not bundle.get("best_solution") or values["score"] > bundle["best_score"]:
        bundle["best_score"] = values["score"]
        bundle["best_solution"] = result["solution"]
        bundle["institutions"] = values["institutions"]


def tables(bundle):
    rows = []
    keys = sorted({(row["problem"], row["name"]) for row in bundle["runs"]})
    for group, name in keys:
        selected = [r for r in bundle["runs"] if r["problem"] == group and r["name"] == name]
        values = [r["score"] for r in selected]
        apartments = group == "apartments"
        rows.append({
            "problem": group, "method": name, "objective": "max F" if apartments else "min f",
            "runs": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0,
            "best": max(values) if apartments else min(values),
            "assigned_mean": statistics.mean(r["satisfied_count"] for r in selected) if apartments else "",
            "weight_mean": statistics.mean(r["weight_sum"] for r in selected) if apartments else "",
            "quota_deviation_mean": statistics.mean(r["quota_deviation"] for r in selected) if apartments else "",
            "violations_max": max(r["violation_count"] for r in selected) if apartments else "",
            "success_share": sum(v <= 1e-4 for v in values) / len(values) if not apartments else "",
            "seconds_mean": statistics.mean(r["seconds"] for r in selected),
            "evaluations_mean": statistics.mean(r["evaluations"] for r in selected),
        })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(stream.getvalue().encode("utf-8-sig"))


def save_bundle(root, bundle):
    folder = root / "results" / bundle["mode"] / f"lab{bundle['lab']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    if bundle["lab"] == 6:
        # Этот протокол прямо требуется в ЛР6; один файл на всю серию.
        protocol = []
        names = ["greedy", "tabu", "anneal", "genetic", "local"]
        for row in bundle["runs"]:
            if row["name"] == "ucb":
                for used, index, gain, cost, count in row["choices"]:
                    protocol.append(json.dumps({"seed": row["seed"], "evaluations": used,
                                                "method": names[index], "gain": gain,
                                                "cost": cost, "improvements": count}))
        (folder / "protocol.jsonl").write_text("\n".join(protocol) + "\n", encoding="utf-8")
    write_csv(folder / "table.csv", tables(bundle))
    from common.plots import draw_plot
    draw_plot(bundle, folder / "plot.png")
    # Общая сводка содержит только квартирную задачу на том же файле данных.
    summary = []
    for file in sorted(folder.parent.glob("lab*/results.json")):
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved["data_sha256"] == bundle["data_sha256"] and saved["hashes"] == bundle["hashes"]:
            summary.extend({"lab": saved["lab"], **r} for r in tables(saved) if r["problem"] == "apartments")
    write_csv(folder.parent / "summary.csv", summary)
    print(f"Сохранено: {folder.relative_to(root)}")
