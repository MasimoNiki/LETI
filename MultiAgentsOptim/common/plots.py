"""Рисунки по сохранённым сериям, без повторного запуска оптимизаторов."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

from common.output import tables


def draw_plot(bundle, path):
    lab = bundle["lab"]
    rows = bundle["runs"]
    cfg = bundle["config"]
    colors = ["#075985", "#cb521e", "#058274", "#753b94", "#857132", "#172239"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    count = {1: 2, 2: 2, 3: 3, 4: 3, 5: 2, 6: 2}[lab]
    fig, axes = plt.subplots(count, 1, figsize=(9, 2.5 * count), layout="constrained")

    def series(name, group="apartments"):
        return [r for r in rows if r["name"] == name and r["problem"] == group]

    def curve(ax, runs, label, index, field=None):
        curves = []
        for row in runs:
            if field:
                points = [(a["generation"], a[field]) for a in row["population_history"]]
            else:
                points = row["history"]
            x, y = np.array(points, dtype=float).T
            if lab == 2:
                x = np.ceil((x - 1) / cfg["trials"])
            if lab == 4:
                x = x / cfg["population"] - 1

            shown = np.maximum(y, 1e-16) if lab == 4 else y
            ax.plot(x, shown, color=colors[index], alpha=0.11, lw=0.8)
            curves.append(y)
        size = min(map(len, curves))
        ys = np.array([a[:size] for a in curves])
        mean = ys.mean(axis=0)
        if lab == 4:
            mean = np.maximum(mean, 1e-16)
        ax.plot(x[:size], mean, color=colors[index], label=label, lw=2)
        if lab == 2 and len(runs) == 10:
            error = 2.262 * ys.std(axis=0, ddof=1) / np.sqrt(10)
            ax.fill_between(x[:size], mean - error, mean + error, alpha=0.2, color=colors[index])

    if lab == 1:
        names = ["greedy", "english", "first_price", "vickrey"]
        for ax, key, title in zip(axes, ["score", "quota_deviation"], ["Качество F", "Отклонение, м²"]):
            for i, name in enumerate(names):
                group = series(name)
                ax.plot([r["seed"] for r in group], [r[key] for r in group], ".-",
                        color=colors[i], label=["Жадный", "Английский", "Первая цена", "Викри"][i])
            ax.set(xlabel="Seed", ylabel=title)
    if lab == 2:
        for i, prefix in enumerate(["tabu", "sa"]):
            best = max((r for r in tables(bundle) if r["method"].startswith(prefix)), key=lambda r: r["mean"])
            for ax in axes:
                curve(ax, series(best["method"]), best["method"], i)
                ax.set(xlabel="Итерации", ylabel="Лучшая F")
        axes[0].set_xlim(0, cfg["budget"] // cfg["trials"])
        axes[1].set_xlim(0, max(1, cfg["budget"] // cfg["trials"] // 5))
        axes[1].set_title("Начало поиска")
    if lab == 3:
        for ax, field, title in zip(axes, ["best", "mean", "variance"],
                                    ["Лучшая F", "Средняя F", "Дисперсия генов"]):
            for i, name in enumerate(["memory0", "memory5"]):
                curve(ax, series(name), ["Без памяти", "Память 5"][i], i, field)
            ax.set(xlabel="Поколение", ylabel=title)
    if lab == 4:
        for ax, group in zip(axes, ["sphere", "rastrigin", "rosenbrock"]):
            for i, name in enumerate(["pso", "aco", "gwo", "gsa"]):
                curve(ax, series(name, group), name.upper(), i)
            ax.set(title=group.capitalize(), xlabel="Итерации", ylabel="Лучшая f, лог. шкала", yscale="log")
    if lab == 5:
        for ax, source in zip(axes, ["lab2", "lab3"]):
            selected = [r for r in tables(bundle) if r["method"].startswith(source)]
            labels = ["Лучший\nв конце", "Лучший\nв ходе", "Первый\nв конце", "Первый\nв ходе",
                      "Без спуска", "Случ.\nв конце", "Случ.\nв ходе"]
            for i, row in enumerate(selected):
                y = [r["score"] for r in series(row["method"])]
                ax.scatter([i] * len(y), y, alpha=0.35, color=colors[0])
                ax.plot(i, row["mean"], "_", ms=20, mew=3, color=colors[1])
            ax.set_xticks(range(len(labels)), labels, fontsize=10)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            if max(r["best"] for r in selected) == min(r["mean"] for r in selected):
                y = selected[0]["mean"]
                ax.set_ylim(y - 0.02, y + 0.02)
            ax.set(ylabel="Итоговая F", title="Старт из ЛР" + source[-1])
    if lab == 6:
        names = ["greedy", "tabu", "anneal", "genetic", "local"]
        for i, name in enumerate(names + ["ucb"]):
            curve(axes[0], series(name), name, i)
        first = series("ucb")[0]
        used, choices = np.array(first["choices"]).T[:2]
        axes[1].scatter(used, choices, color=colors[0], s=9)
        axes[1].set_yticks(range(5), names)
        axes[1].set(ylabel="Выбор UCB", title=f"Seed {first['seed']}")
        axes[0].set_ylabel("Лучшая F")
        for ax in axes:
            ax.set_xlabel("Оценки F")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=10, ncol=3, loc="best")
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "results"
    paths = list((folder / "full").glob("lab*/results.json")) + [folder / "subset/results.json"]
    for path in paths:
        if path.exists():
            draw_plot(json.loads(path.read_text(encoding="utf-8")), path.with_name("plot.png"))
