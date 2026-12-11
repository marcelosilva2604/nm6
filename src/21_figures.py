"""Figures of the article and supplement, read from the aggregate results in outputs/. No model is fit."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

DATA = ROOT / "outputs"
OUT = ROOT / "results" / "figures"
GROUPS = {
    "NH White": "Non-Hispanic White",
    "NH Black": "Non-Hispanic Black",
    "Hispanic": "Hispanic",
    "NH Asian": "Non-Hispanic Asian",
}
ANALYSES = [
    ("test_results.json", "Primary analysis"),
    ("sens_no_apgar.json", "Apgar score omitted"),
    ("sens_imputed.json", "Unknown values imputed"),
    ("sens_ga34.json", "Gestational age ≥34 weeks"),
    ("sens_all_births.json", "All live births"),
    ("sens_no_imputed_race.json", "Imputed maternal race excluded"),
    ("sens_plausible.json", "Implausible values excluded"),
]
BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#262626"
GRAY = "#777777"
GRID = "#E5E5E5"
MARGIN_PP = 2.0
PER_1000 = 1000
TO_PP = 100
WIDTH = 6.5

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.axisbelow": True,
    "lines.linewidth": 1.25,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 200,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})


def load_inputs():
    with (DATA / "cohort_flow.csv").open(newline="") as handle:
        flow = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    results = {
        filename: json.loads((DATA / filename).read_text())
        for filename, _ in ANALYSES
    }
    exploratory = json.loads((DATA / "exploratory_ga.json").read_text())
    return flow, results, exploratory


def index_cells(result):
    cells = {(c["group"], c["spec"], str(c["year"])): c for c in result["cells"]}
    if len(cells) != len(result["cells"]):
        raise ValueError("Duplicate group/specification/year cells")
    return cells


def require_close(actual, expected, context):
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError(f"{context}: {actual} != {expected}")


def validate_inputs(flow, results, exploratory):
    """Check the aggregates that underlie the five requested figures."""
    for row in flow:
        require_close(
            row["residents"] - row["ga_unknown"] - row["under_22"],
            row["population"], f"Cohort exclusions, {row['year']}",
        )
    for filename, result in results.items():
        cells = index_cells(result)
        for spec in (1, 2):
            total = cells[("All", spec, "all")]
            require_close(total["births"], result["n"], f"{filename}: total births")
            require_close(total["deaths"], result["deaths"], f"{filename}: total deaths")
        for (group, spec, year), cell in cells.items():
            mate = cells[(group, 3 - spec, year)]
            for field in ("births", "deaths"):
                require_close(cell[field], mate[field], f"{filename}: specifications, {field}")
                if year == "all":
                    summed = sum(c[field] for c in result["cells"]
                                 if c["group"] == group and c["spec"] == spec
                                 and c["year"] != "all")
                    require_close(summed, cell[field], f"{filename}: annual sum, {group}, {field}")
                if group == "All":
                    summed = sum(c[field] for c in result["cells"]
                                 if c["group"] != "All" and c["spec"] == spec
                                 and str(c["year"]) == year)
                    require_close(summed, cell[field], f"{filename}: group sum, {year}, {field}")
            if "curve" in cell:
                curve = np.asarray(cell["curve"], dtype=float)
                if curve.shape != (5, 3):
                    raise ValueError(f"{filename}: expected five [predicted, observed, births] bands")
                require_close(curve[:, 2].sum(), cell["births"], f"{filename}: curve births")
                observed = np.dot(curve[:, 1], curve[:, 2])
                expected = np.dot(curve[:, 0], curve[:, 2])
                require_close(observed, cell["deaths"], f"{filename}: curve deaths")
                require_close(observed / expected, cell["oe"], f"{filename}: curve O/E")
        for group in GROUPS:
            primary = result["primary"][group]
            with_spec, without_spec = [cells[(group, spec, "all")] for spec in (1, 2)]
            require_close(primary["deaths"], with_spec["deaths"], f"{filename}: primary deaths")
            for label, cell in (("with", with_spec), ("without", without_spec)):
                require_close(primary[f"sensitivity_{label}_race"], cell["0.01"]["sensitivity"],
                              f"{filename}: primary sensitivity")
            require_close(primary["difference"],
                          without_spec["0.01"]["sensitivity"] - with_spec["0.01"]["sensitivity"],
                          f"{filename}: primary difference")
            low, high = primary["ci98.75"]
            if not low <= primary["difference"] <= high:
                raise ValueError(f"{filename}: interval does not contain its estimate")

    main = index_cells(results["test_results.json"])
    test_flow = [r for r in flow if 2019 <= r["year"] <= 2023]
    for row in test_flow:
        cell = main[("All", 1, str(row["year"]))]
        require_close(row["population"], cell["births"], "Flow vs test births")
        require_close(row["neonatal_deaths"], cell["deaths"], "Flow vs test deaths")
    for group in GROUPS:
        rows = [r for r in exploratory["test_observed_expected"]
                if r["stratum"].startswith("GA ") and r["group"] == group]
        deaths = sum(r["deaths"] for r in rows)
        require_close(deaths, main[(group, 1, "all")]["deaths"], "Gestational-age death sum")
        for spec, key in ((1, "oe_with"), (2, "oe_without")):
            expected = sum(r["deaths"] / r[key] for r in rows)
            require_close(deaths / expected, main[(group, spec, "all")]["oe"],
                          "Gestational-age O/E reconciliation")


def save_figure(fig, stem):
    """Keep the requested physical size and reject clipped or undersized text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if text.get_fontsize() < 7:
            raise ValueError(f"{stem}: font below 7 pt: {text.get_text()}")
        box = text.get_window_extent(renderer)
        if (box.x0 < bounds.x0 - 1 or box.y0 < bounds.y0 - 1
                or box.x1 > bounds.x1 + 1 or box.y1 > bounds.y1 + 1):
            raise ValueError(f"{stem}: text outside canvas: {text.get_text()!r}")
    fig.savefig(OUT / f"{stem}.pdf", metadata={"Creator": "make_figures.py (matplotlib)"})
    print(f"Wrote {stem}.pdf")
    plt.close(fig)


def spec_style(spec):
    if spec == 1:
        return dict(color=BLUE, marker="o", linestyle="-", markersize=4,
                    markerfacecolor=BLUE, markeredgewidth=0.8, zorder=4)
    return dict(color=ORANGE, marker="s", linestyle="--", markersize=5.2,
                markerfacecolor="white", markeredgewidth=1.05, zorder=3)


def specification_legend(fig, y=0.98, markers_only=False):
    styles = [spec_style(spec) for spec in (1, 2)]
    if markers_only:
        for style in styles:
            style["linestyle"] = "none"
    handles = [Line2D([], [], **style) for style in styles]
    fig.legend(handles, ["With race and ethnicity", "Without race and ethnicity"],
               loc="upper center", bbox_to_anchor=(0.52, y), ncol=2,
               frameon=False, handlelength=2.8, columnspacing=2.2)


def group_label(ax, label):
    # Facet identifiers, not a figure title.
    ax.text(0, 1.045, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.5, fontweight="bold")


def figure1(flow):
    totals = {k: sum(r[k] for r in flow) for k in flow[0] if k != "year"}
    fig, ax = plt.subplots(figsize=(WIDTH, 5.4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, fill="white", edge=GRAY):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0.85,
                               edgecolor=edge, facecolor=fill, zorder=2))

    def label(x, y, text, size=9, weight="normal", align="center"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size,
                fontweight=weight, linespacing=1.4, zorder=3)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                    mutation_scale=9, linewidth=0.9, color=GRAY,
                                    shrinkA=0, shrinkB=1, zorder=1))

    first, last = min(r["year"] for r in flow), max(r["year"] for r in flow)
    box(0.045, 0.825, 0.53, 0.125, fill="#F5F6F7")
    label(0.31, 0.91, f"Linked birth records, {first}–{last}", weight="bold")
    label(0.31, 0.86, f"{totals['records']:,} records", size=10)
    box(0.625, 0.56, 0.34, 0.25)
    label(0.65, 0.777, "Excluded", weight="bold", align="left")
    exclusion_lines = [
        ("Non-U.S. residents", totals["records"] - totals["residents"]),
        ("Unknown gestational age", totals["ga_unknown"]),
        ("Gestational age <22 weeks", totals["under_22"]),
    ]
    for y, (name, count) in zip((0.723, 0.665, 0.607), exclusion_lines):
        label(0.65, y + 0.009, name, size=7.8, align="left")
        label(0.65, y - 0.018, f"{count:,}", size=8.7, align="left")
    arrow((0.31, 0.825), (0.31, 0.54))
    arrow((0.31, 0.70), (0.625, 0.70))
    box(0.045, 0.395, 0.53, 0.145, fill="#EDF5F9", edge=BLUE)
    label(0.31, 0.505, "Analyzed cohort", weight="bold")
    label(0.31, 0.461, f"{totals['population']:,} births", size=10)
    label(0.31, 0.422, f"{totals['neonatal_deaths']:,} neonatal deaths")

    ax.plot([0.31, 0.31], [0.395, 0.335], color=GRAY, linewidth=0.9, zorder=1)
    ax.plot([0.17, 0.83], [0.335, 0.335], color=GRAY, linewidth=0.9, zorder=1)
    stages = [
        (0.025, "Development", (2016, 2017), "Fit 2016; validate 2017\nRefit 2016–2017"),
        (0.355, "Calibration", (2018, 2018), "Recalibration\nand thresholds"),
        (0.685, "Test", (2019, 2023), "Single frozen\ntest evaluation"),
    ]
    for x, name, years, detail in stages:
        rows = [r for r in flow if years[0] <= r["year"] <= years[1]]
        births = sum(r["population"] for r in rows)
        deaths = sum(r["neonatal_deaths"] for r in rows)
        period = str(years[0]) if years[0] == years[1] else f"{years[0]}–{years[1]}"
        center = x + 0.145
        arrow((center, 0.335), (center, 0.29))
        box(x, 0.035, 0.29, 0.255)
        label(center, 0.257, name, weight="bold", size=9.2)
        label(center, 0.222, period, size=8.5)
        label(center, 0.172, f"{births:,} births", size=8.5)
        label(center, 0.136, f"{deaths:,} neonatal deaths", size=7.8)
        label(center, 0.076, detail, size=7.7)
    save_figure(fig, "figure1")


def figure2(results):
    fig = plt.figure(figsize=(WIDTH, 8.35))
    label_ax = fig.add_axes([0.035, 0.13, 0.405, 0.805])
    ax = fig.add_axes([0.455, 0.13, 0.515, 0.805], sharey=label_ax)
    positions = []
    y = 0.0
    for group, name in GROUPS.items():
        label_ax.text(0, y, name, fontsize=9.5, fontweight="bold", va="center")
        for i, (filename, analysis) in enumerate(ANALYSES):
            y += 1
            positions.append((group, filename, y, i == 0))
            label_ax.text(0.035, y, analysis, fontsize=8,
                          fontweight="bold" if i == 0 else "normal", va="center")
        y += 1.65
    ax.set_ylim(y - 0.9, -0.7)
    label_ax.set_xlim(0, 1)
    label_ax.axis("off")
    ax.axvspan(-MARGIN_PP, MARGIN_PP, facecolor="#EEEEEE", zorder=0)
    for boundary in (-MARGIN_PP, MARGIN_PP):
        ax.axvline(boundary, color="#B7B7B7", linewidth=0.65, linestyle=(0, (3, 3)))
    ax.axvline(0, color=GRAY, linewidth=0.9, zorder=1)
    values = []
    for group, filename, row, primary in positions:
        entry = results[filename]["primary"][group]
        point = entry["difference"] * TO_PP
        low, high = np.asarray(entry["ci98.75"]) * TO_PP
        values.extend((low, high))
        color = BLUE if primary else "#555555"
        ax.errorbar(point, row, xerr=[[point - low], [high - point]],
                    fmt="D" if primary else "o", color=color,
                    markersize=5.2 if primary else 4,
                    markerfacecolor=color if primary else "white",
                    markeredgewidth=1.05 if primary else 0.85,
                    elinewidth=1.65 if primary else 1,
                    capsize=2.5 if primary else 2, zorder=4 if primary else 3)
    limit = math.ceil((max(abs(v) for v in values) + 0.25) * 2) / 2
    ax.set_xlim(-limit, limit)
    ax.set_xticks(np.arange(math.ceil(-limit), math.floor(limit) + 1))
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.spines["left"].set_visible(False)
    handles = [
        Line2D([], [], marker="D", color=BLUE, markersize=5, linewidth=1.65),
        Line2D([], [], marker="o", markerfacecolor="white", color="#555555",
               markersize=4, linewidth=1),
    ]
    fig.legend(handles, ["Primary analysis", "Sensitivity analyses"], frameon=False,
               ncol=2, loc="upper center", bbox_to_anchor=(0.52, 0.987), columnspacing=2.5)
    fig.text(0.51, 0.075, "Difference in sensitivity (percentage points)",
             ha="center", fontsize=9)
    fig.text(0.51, 0.050, "Without minus with race and ethnicity", ha="center", fontsize=8.5)
    fig.text(0.51, 0.022, "Bars: 98.75% intervals   |   Shaded region: prespecified ±2-point margin",
             ha="center", fontsize=8)
    save_figure(fig, "figure2")


def figure3(main):
    cells = index_cells(main)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.975, bottom=0.105, top=0.89,
                        hspace=0.27, wspace=0.20)
    specification_legend(fig)
    for ax, (group, name) in zip(axes.flat, GROUPS.items()):
        ax.set_xscale("log")
        ax.set_yscale("log")
        curves = [np.asarray(cells[(group, s, "all")]["curve"])[:, :2] * PER_1000
                  for s in (1, 2)]
        if any(np.any(curve <= 0) for curve in curves):
            raise ValueError("Log calibration curves require positive observed and predicted values")
        # Identical x/y limits and aspect prevent visual distortion of calibration.
        limits = (0.05, 1200)
        ax.plot(limits, limits, color="#8A8A8A", linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        for spec, curve in zip((1, 2), curves):
            ax.plot(curve[:, 0], curve[:, 1], **spec_style(spec))
        ax.set(xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ticks = [0.1, 1, 10, 100, 1000]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(color=GRID, linewidth=0.5)
        group_label(ax, name)
    fig.text(0.555, 0.035, "Mean predicted neonatal deaths per 1,000 births (log scale)",
             ha="center", fontsize=9)
    fig.text(0.025, 0.50, "Observed neonatal deaths per 1,000 births (log scale)",
             va="center", rotation=90, fontsize=9)
    save_figure(fig, "figure3")


def figure4(main):
    cells = index_cells(main)
    years = sorted({int(c["year"]) for c in main["cells"] if c["year"] != "all"})
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.13, top=0.85,
                        hspace=0.43, wspace=0.22)
    specification_legend(fig, y=0.99)
    values = [cells[(g, s, str(year))]["oe"] for g in GROUPS for s in (1, 2) for year in years]
    lower = math.floor((min(values + [1]) - 0.015) * 20) / 20
    upper = math.ceil((max(values + [1]) + 0.015) * 20) / 20
    for ax, (group, name) in zip(axes.flat, GROUPS.items()):
        ax.axhline(1, color=GRAY, linewidth=0.9, linestyle=(0, (3, 3)))
        for spec in (1, 2):
            ax.plot(years, [cells[(group, spec, str(year))]["oe"] for year in years],
                    **spec_style(spec))
        ax.set(xlim=(min(years) - 0.2, max(years) + 0.2), ylim=(lower, upper))
        ax.set_xticks(years)
        ax.set_yticks(np.arange(math.ceil(lower * 10), math.floor(upper * 10) + 1) / 10)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        group_label(ax, name)
    fig.text(0.555, 0.035, "Birth year", ha="center", fontsize=9)
    fig.text(0.025, 0.49, "Observed-to-expected ratio", va="center", rotation=90, fontsize=9)
    save_figure(fig, "figure4")


def figure_s1(exploratory):
    rows = [r for r in exploratory["test_observed_expected"] if r["stratum"].startswith("GA ")]
    # Filter out birth-weight strata explicitly; their populations overlap GA strata.
    strata = sorted({r["stratum"] for r in rows}, key=lambda s: int(s.split()[1].split("-")[0]))
    labels = [s.removeprefix("GA ").replace("-", "–").replace(" or more", "+") for s in strata]
    lookup = {(r["group"], r["stratum"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.13, top=0.85,
                        hspace=0.43, wspace=0.22)
    specification_legend(fig, y=0.99, markers_only=True)
    values = [r[k] for r in rows for k in ("oe_with", "oe_without")]
    lower = math.floor((min(values + [1]) - 0.025) * 20) / 20
    upper = math.ceil((max(values + [1]) + 0.025) * 20) / 20
    for ax, (group, name) in zip(axes.flat, GROUPS.items()):
        ax.axvline(1, color=GRAY, linewidth=0.9, linestyle=(0, (3, 3)))
        for y, stratum in enumerate(strata):
            row = lookup[(group, stratum)]
            ax.plot([row["oe_with"], row["oe_without"]], [y, y],
                    color="#A5A5A5", linewidth=0.9, zorder=2)
            for spec, key in ((1, "oe_with"), (2, "oe_without")):
                style = spec_style(spec)
                style["linestyle"] = "none"
                ax.plot(row[key], y, **style)
        ax.set(xlim=(lower, upper), ylim=(len(strata) - 0.55, -0.45))
        ax.set_yticks(range(len(strata)), labels)
        ax.set_xticks(np.arange(math.ceil(lower * 10), math.floor(upper * 10) + 1) / 10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        group_label(ax, name)
    fig.text(0.565, 0.035, "Observed-to-expected ratio", ha="center", fontsize=9)
    fig.text(0.025, 0.49, "Gestational age (weeks)", va="center", rotation=90, fontsize=9)
    save_figure(fig, "figure_s1")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    flow, results, exploratory = load_inputs()
    validate_inputs(flow, results, exploratory)
    print("Aggregate validation passed.")
    figure1(flow)
    figure2(results)
    figure3(results["test_results.json"])
    figure4(results["test_results.json"])
    figure_s1(exploratory)


if __name__ == "__main__":
    main()
