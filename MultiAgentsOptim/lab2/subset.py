"""Дополнительная серия ЛР2 на части того же файла. В §9 не попадает."""

import json
from pathlib import Path

import yaml

from common.output import tables, write_csv
from common.problem import make_problem
from lab2.main import run
from run import file_hashes, load_data


def subset(data):
    flats = [a for a in data["apartments"] if a["building"] in (1, 2, 4)]
    index = {a["id"]: j for j, a in enumerate(flats)}
    institutes = data["institutions"][:5]
    ids = {i["id"] for i in institutes}
    owners = []
    for person in data["owners"]:
        if person["institution_id"] in ids:
            allowed = [index[j] for j in person["allowed_apartment_ids"] if j in index]
            owners.append(dict(person, id=len(owners), allowed_apartment_ids=allowed))
    return make_problem({"apartments": [dict(a, id=j) for j, a in enumerate(flats)],
                         "institutions": institutes, "owners": owners})


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/var3.yaml").read_text(encoding="utf-8"))
    settings = yaml.safe_load((root / "settings.yaml").read_text(encoding="utf-8"))
    cfg = settings["lab2"]
    cfg.pop("quick")
    cfg["seed"] = settings["seed"]
    data, digest = load_data(root, config)
    p = subset(data)
    result = {"lab": 2, "mode": "subset", "config": cfg, "data_sha256": digest,
              "hashes": file_hashes(root), "owners": p["n"], "flats": p["m"], "runs": []}
    run(p, cfg, result)
    folder = root / "results/subset"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    write_csv(folder / "table.csv", tables(result))
