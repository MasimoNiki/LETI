"""Примеры: python -m run --lab all --quick; python -m run --lab 2."""

import argparse
import hashlib
import importlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import yaml

from check_data import check_data
from common.output import save_bundle
from common.problem import make_problem
from generate_data import build_data, json_bytes, save_data


def load_data(root, config):
    path = root / "data" / f"var{config['variant']}.json"
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    recorded = path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    if recorded != digest:
        raise ValueError("SHA-256 не совпадает. Исходные данные были изменены.")
    data = json.loads(payload)
    errors = check_data(data, config)
    if errors:
        raise ValueError("\n".join(errors))
    return data, digest


def file_hashes(root):
    paths = [root / name for name in ("run.py", "check_data.py", "generate_data.py",
                                      "configs/var3.yaml", "settings.yaml")]
    for folder in ["common", "lab1", "lab2", "lab3", "lab4", "lab5", "lab6"]:
        paths.extend(sorted((root / folder).glob("*.py")))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.name != "plots.py"}


def main():
    parser = argparse.ArgumentParser(description="Шесть лабораторных, трек A, вариант 3")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--lab", choices=["1", "2", "3", "4", "5", "6", "all"])
    action.add_argument("--make-data", action="store_true")
    action.add_argument("--check-data", action="store_true")
    parser.add_argument("--config", default="configs/var3.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Короткая проверка, не полный эксперимент")
    parser.add_argument("--details", action="store_true", help="Добавить протокол торгов ЛР1 в results.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.runs is not None and (args.runs < 1 or args.lab is None):
        parser.error("--runs должен быть >= 1 и используется с --lab")
    if args.check_data and args.seed is not None:
        parser.error("При проверке seed читается из данных")

    try:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = root / config_path
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if args.make_data:
            folder = root / "data"
            if folder.exists() and any(folder.iterdir()):
                raise ValueError("Данные уже есть. Используйте --check-data или --lab; генерация их не перезаписывает.")
            seed = config["seed"] if args.seed is None else args.seed
            data = build_data(config, seed)
            errors = check_data(data, config)
            if errors:
                raise ValueError("\n".join(errors))
            save_data(data, folder)
            print(f"Данные созданы: вариант {config['variant']}, seed {seed}")
            return

        data, digest = load_data(root, config)
        if args.check_data:
            regenerated = build_data(config, data["metadata"]["seed"])
            payload = (root / "data" / f"var{config['variant']}.json").read_bytes()
            if json_bytes(regenerated) != payload:
                raise ValueError("Повторная генерация с сохранённым seed даёт другие байты")
            print(f"Проверка пройдена: вариант {config['variant']}, seed данных {data['metadata']['seed']}")
            return

        problem = make_problem(data)
        settings = yaml.safe_load((root / "settings.yaml").read_text(encoding="utf-8"))
        mode = "quick" if args.quick else "full"
        if not args.quick and (args.runs is not None or args.seed is not None or args.details):
            mode = "trial"
        hashes = file_hashes(root)
        if args.quick:
            print("QUICK: короткая проверка всех механизмов. Для отчёта нужен запуск без --quick.")
        print(f"Данные: seed {data['metadata']['seed']}, SHA-256 {digest}")

        def get_config(number):
            cfg = settings[f"lab{number}"].copy()
            quick = cfg.pop("quick", {})
            if args.quick:
                cfg.update(quick)
            cfg["seed"] = settings["seed"] if args.seed is None else args.seed
            if args.runs is not None:
                cfg["runs"] = args.runs
                if number == 4:
                    cfg["tuning_runs"] = args.runs
            cfg["details"] = args.details
            return cfg

        def execute(number):
            cfg = get_config(number)
            bundle = {"lab": number, "mode": mode, "data_seed": data["metadata"]["seed"],
                      "data_sha256": digest, "hashes": hashes, "config": cfg, "runs": [],
                      "python": platform.python_version(),
                      "packages": {name: version(name) for name in ("PyYAML", "numpy", "matplotlib")}}
            module = importlib.import_module(f"lab{number}.main")
            if number == 5:
                sources = {}
                for previous in [2, 3]:
                    path = root / "results" / mode / f"lab{previous}" / "results.json"
                    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                    if (saved.get("data_sha256") != digest or saved.get("hashes") != hashes
                            or saved.get("config") != get_config(previous)):
                        print(f"Для ЛР5 сначала выполняется ЛР{previous} на тех же данных и настройках.")
                        execute(previous)
                        saved = json.loads(path.read_text(encoding="utf-8"))
                    sources[f"lab{previous}"] = saved["best_solution"]
                module.run(problem, cfg, bundle, sources)
            else:
                module.run(problem, cfg, bundle)
            save_bundle(root, bundle)
            return bundle

        for number in range(1, 7) if args.lab == "all" else [int(args.lab)]:
            execute(number)
    except (OSError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
