"""Сводные таблицы и график. После author2_robustness.py запустите python author2_compare.py."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results" / "author2_robustness"
CELL = ["dataset", "epsilon", "ratio"]
UNIT = CELL + ["split_id", "repeat"]
REFERENCE = "no_calib"
METHODS = ["shift", "direct", "direct_joint"]
NAMES = ["split", "reuse"]
LABELS = {"shift":"Поправка b", "direct":"Прямой порог", "direct_joint":"Три порога"}
COLUMNS = [s+"_"+m for m in METHODS for s in NAMES]


def compare(data):
    data = data.copy()
    data["arm"] = data.strategy.replace({"separate_split":"split"}) + "_" + data.method
    data.loc[data.strategy == REFERENCE, "arm"] = REFERENCE
    wide = data.pivot(index=UNIT, columns="arm", values="cost")
    assert wide.shape == (900, 9) and not wide.isna().any().any()
    summary = data.groupby(CELL + ["arm"]).agg(
        mean_cost=("cost", "mean"), sd_cost=("cost", "std"), mean_FN=("FN", "mean"),
        mean_FP=("FP", "mean"), mean_threshold=("probability_threshold", "mean"),
        mean_b=("b","mean"), mean_n=("n_test","mean")).reset_index()
    summary["cost_per_1000"] = 1000 * summary.mean_cost / summary.mean_n
    # Both fixed actions are evaluated only as references on the test set.
    summary = summary.merge(data.groupby(CELL).n_positive.mean().reset_index(), on=CELL)
    summary["approve_all"] = summary.ratio * summary.n_positive
    summary["reject_all"] = summary.mean_n - summary.n_positive
    summary["beats_both_constants"] = summary.mean_cost < summary[["approve_all","reject_all"]].min(axis=1)
    summary.to_csv(ROOT/"strategies.csv", index=False, float_format="%.8g")
    means = wide.groupby(level=CELL).mean()
    saving = (1-means.div(means[REFERENCE], axis=0))*100
    saving[COLUMNS].to_csv(ROOT/"savings_pct.csv", float_format="%.6f")
    wide.to_csv(ROOT/"paired_costs.csv")
    contrasts = [(name, REFERENCE) for name in COLUMNS]
    for s in NAMES:
        contrasts.extend([(s+"_"+m, s+"_raw") for m in METHODS])
        contrasts.extend([(s+"_direct", s+"_shift"), (s+"_direct_joint", s+"_shift"),
                          (s+"_direct_joint", s+"_direct")])
    contrasts.extend([("reuse_"+m, "split_"+m) for m in METHODS])
    tables = []
    for left, right in contrasts:
        delta = wide[left] - wide[right]
        by_split = delta.groupby(level=CELL + ["split_id"]).agg(["mean","var","size"])
        assert by_split["size"].eq(10).all()
        # Monte Carlo error conditional on our five fixed splits. The splits overlap.
        part = pd.DataFrame(index=means.index)
        part["left"], part["right"] = left, right
        part["mean_diff"] = delta.groupby(level=CELL).mean()
        part["saving_pct"] = -100*part.mean_diff/means[right]
        part["wins_of_50"] = (delta<0).groupby(level=CELL).sum()
        part["ties_of_50"] = (delta==0).groupby(level=CELL).sum()
        part["wins_of_5_splits"] = (by_split["mean"]<0).groupby(level=CELL).sum()
        part["noise_sd"] = np.sqrt(by_split["var"].groupby(level=CELL).mean())
        part["mc_se"] = part.noise_sd / np.sqrt(50)
        part["split_mean_sd"] = by_split["mean"].groupby(level=CELL).std()
        for i in range(5):
            part[f"diff_split_{i}"] = by_split["mean"].xs(i,level="split_id")
        tables.append(part)
    result = pd.concat(tables).reset_index()
    result.to_csv(ROOT/"contrasts.csv", index=False, float_format="%.8g")
    return means, saving, result


def plot(savings):
    frame = savings[COLUMNS]
    fig, ax = plt.subplots(figsize=(11.8, 10.4))
    fig.subplots_adjust(top=0.81, left=0.225, right=0.975, bottom=0.095)
    fig.text(.032, .954, "Как выбор порога меняет стоимость ошибок LR", weight="bold", size=19)
    fig.text(.032, .916, "Экономия относительно модели с полным бюджетом и порогом 1 / (1 + λ), %", size=12)
    scale = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)
    colors = plt.get_cmap("BrBG")
    ax.imshow(frame.to_numpy(), cmap=colors, norm=scale, aspect="auto")
    ax.set_xticks(range(6), ["Отдельно", "Повторно"]*3)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=6)
    for i,m in enumerate(METHODS):
        ax.text((2*i+1)/6, 1.059, LABELS[m], transform=ax.transAxes, ha="center", weight="bold", size=12)
    labels = [f"{ds.upper()}    ε = {eps:g}    {ratio}:1".replace(".",",") for ds,eps,ratio in frame.index]
    ax.set_yticks(range(len(frame)), labels)
    for row, values in enumerate(frame.to_numpy()):
        for col, value in enumerate(values):
            rgba = colors(scale(value))
            brightness = 0.3*rgba[0]+0.59*rgba[1]+0.11*rgba[2]
            text = f"{value:+.2f}".replace(".",",") if abs(value)>=0.005 else "0,00"
            ax.text(col, row, text, ha="center", va="center", size=10,
                    color="white" if brightness < .52 else "#17232c")
    for y in [2.5,5.5,8.5,11.5,14.5]:
        ax.axhline(y, color="#374755" if y==8.5 else "white", lw=2)
    for x in (1.5,3.5):
        ax.axvline(x, color="white", lw=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.032,.052,"Зелёный — экономия. Коричневый — рост затрат. Насыщенность цвета ограничена ±15 п. п.",size=10)
    fig.text(.032,.025,"В каждой ячейке 5 разбиений × 10 повторов. Для трёх порогов бюджет выбора делится поровну.",size=10)
    fig.savefig(ROOT/"savings.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    metrics, savings, comparisons = compare(pd.read_csv(ROOT/"trials.csv"))
    plot(savings)
    print(metrics[[REFERENCE]+COLUMNS].round(1).to_string())
    print(savings[COLUMNS].round(2).to_string())
