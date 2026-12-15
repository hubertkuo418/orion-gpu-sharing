"""Aggregate results/ into markdown tables + figures (results/figures/*.png).

  python experiments/analyze.py main      # baseline comparison (results/main)
  python experiments/analyze.py sweep     # static BE-budget sweep (results/sweep)
  python experiments/analyze.py adapt     # adaptive budget (results/adapt*)
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORION = os.path.expanduser("~/orion")
from paths import results_dir

RES = results_dir()
FIG = f"{RES}/figures"
os.makedirs(FIG, exist_ok=True)

# reference palette (light): fixed slot order; baselines recede in gray
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
SYS_ORDER = ["ideal", "temporal", "timeslice", "streams", "mps", "reef", "orion", "orion_lite", "orion_adapt"]
SYS_LABEL = {"ideal": "Ideal (HP only)", "temporal": "Temporal", "timeslice": "Time-slicing",
             "streams": "Streams", "mps": "MPS", "reef": "REEF", "orion": "Orion (ncu)",
             "orion_lite": "Orion-lite (B)", "orion_adapt": "Orion-adapt (A+B)"}
SYS_COLOR = {"orion": BLUE, "orion_lite": ORANGE, "orion_adapt": AQUA}
COMBO_LABEL = {"rnet_rnet": "BE ResNet50-train\nHP ResNet50-inf", "rnet_mnet": "BE ResNet50-train\nHP MobileNetV2-inf",
               "mnet_rnet": "BE MobileNetV2-train\nHP ResNet50-inf", "mnet_mnet": "BE MobileNetV2-train\nHP MobileNetV2-inf"}
COMBOS = list(COMBO_LABEL)
HP_OF = {"rnet_rnet": "rnet", "mnet_rnet": "rnet", "rnet_mnet": "mnet", "mnet_mnet": "mnet"}
BE_OF = {"rnet_rnet": "rnet", "rnet_mnet": "rnet", "mnet_rnet": "mnet", "mnet_mnet": "mnet"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titlecolor": TEXT, "legend.frameon": False,
})


def load(tag):
    rows = []
    for f in glob.glob(f"{RES}/{tag}/*/*/result.json"):
        r = json.load(open(f))
        p = r["params"]
        row = {"system": p["system"], "combo": p["combo"], "rep": p["rep"], "dir": os.path.dirname(f)}
        for k in ("p50_latency", "p95_latency", "p99_latency"):
            row["hp_" + k.split("_")[0]] = (r.get("hp") or {}).get(k, np.nan)
        row["be_tput"] = (r.get("be") or {}).get("throughput", np.nan)
        row.update({k: v for k, v in p.items() if k not in row})
        rows.append(row)
    return pd.DataFrame(rows)


def ideal_and_alone(df):
    """ideal HP latency per HP model, BE-alone throughput per BE model."""
    ide = df[df.system == "ideal"].assign(hp=lambda d: d.combo.map(HP_OF)).groupby("hp")[["hp_p50", "hp_p95", "hp_p99"]].mean()
    alone = df[df.system == "be_alone"].assign(be=lambda d: d.combo.map(BE_OF)).groupby("be").be_tput.mean()
    return ide, alone


def main_fig():
    df = load("main")
    ide, alone = ideal_and_alone(df)
    d = df[~df.system.isin(["ideal", "be_alone"])].copy()
    d["hp_p99_norm"] = d.hp_p99 / d.combo.map(HP_OF).map(ide.hp_p99)
    d["be_norm"] = d.be_tput / d.combo.map(BE_OF).map(alone)
    agg = d.groupby(["combo", "system"]).agg(
        hp_p50=("hp_p50", "mean"), hp_p95=("hp_p95", "mean"), hp_p99=("hp_p99", "mean"),
        hp_p99_std=("hp_p99", "std"), hp_p99_norm=("hp_p99_norm", "mean"),
        be_tput=("be_tput", "mean"), be_norm=("be_norm", "mean"), reps=("rep", "count")).reset_index()

    systems = [s for s in SYS_ORDER if s in set(agg.system)]
    for metric, xlabel, fname, log in [("hp_p99_norm", "HP p99 / ideal p99 (log)", "main_hp_p99.png", True),
                                       ("be_norm", "BE throughput / BE alone", "main_be_tput.png", False)]:
        # horizontal bars: system names read once on the shared y axis, no tick-label collisions
        fig, axes = plt.subplots(1, 4, figsize=(13, 0.42 * len(systems) + 1.4), sharey=True)
        y = np.arange(len(systems))
        for ax, combo in zip(axes, COMBOS):
            sub = agg[agg.combo == combo].set_index("system").reindex(systems)
            vals = sub[metric].values
            ax.barh(y, vals, height=0.62, color=[SYS_COLOR.get(s, GRAY) for s in systems],
                    edgecolor="white", linewidth=2)
            for yi, v in zip(y, vals):
                if np.isfinite(v):
                    ax.text(v * (1.12 if log else 1) + (0 if log else 0.02), yi, f"{v:.2f}" if v < 100 else f"{v:.0f}",
                            ha="left", va="center", fontsize=8, color=TEXT2)
            ax.set_title(COMBO_LABEL[combo], fontsize=8.5)
            ax.grid(axis="y", visible=False)
            if log:
                ax.set_xscale("log")
                ax.set_xlim(0.5, np.nanmax(agg[metric]) * 6)
                ax.axvline(1, color=TEXT2, lw=1, ls="--")
            else:
                ax.set_xlim(0, 1.25)
                ax.axvline(1, color=TEXT2, lw=1, ls="--")
            ax.set_xlabel(xlabel, fontsize=8.5)
        axes[0].set_yticks(y, [SYS_LABEL[s] for s in systems])
        axes[0].invert_yaxis()
        fig.tight_layout()
        fig.savefig(f"{FIG}/{fname}", dpi=160)
        plt.close(fig)

    md = ["| Workload | System | HP p50 (ms) | HP p95 (ms) | HP p99 (ms) | p99 / ideal | BE it/s | BE / alone | runs |",
          "|---|---|---|---|---|---|---|---|---|"]
    for combo in COMBOS:
        hp = HP_OF[combo]
        md.append(f"| {COMBO_LABEL[combo].replace(chr(10), ' / ')} | Ideal | {ide.loc[hp, 'hp_p50']:.2f} | {ide.loc[hp, 'hp_p95']:.2f} | {ide.loc[hp, 'hp_p99']:.2f} | 1.00 | – | – | |")
        for s in systems:
            r = agg[(agg.combo == combo) & (agg.system == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            md.append(f"| | {SYS_LABEL[s]} | {r.hp_p50:.2f} | {r.hp_p95:.2f} | {r.hp_p99:.2f} | {r.hp_p99_norm:.2f} | {r.be_tput:.2f} | {r.be_norm:.2f} | {r.reps} |")
    md.append("")
    md.append("BE alone (it/s): " + ", ".join(f"{k}: {v:.2f}" for k, v in alone.items()))
    open(f"{RES}/main_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def sweep_fig():
    rows = []
    for f in glob.glob(f"{RES}/sweep/b*/orion_lite/*/result.json"):
        r = json.load(open(f))
        b = int(f.split("/sweep/b")[1].split("/")[0])
        rows.append({"budget_us": b / 1000, "combo": r["params"]["combo"], "hp_p95": r["hp"]["p95_latency"],
                     "hp_p99": r["hp"]["p99_latency"], "be_tput": r["be"]["throughput"]})
    d = pd.DataFrame(rows).sort_values("budget_us")
    main = load("main")
    ide, alone = ideal_and_alone(main) if not main.empty else (None, None)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, combo in zip(axes, COMBOS):
        s = d[d.combo == combo]
        ax.plot(s.budget_us, s.hp_p99, color=BLUE, lw=2, marker="o", ms=5, label="HP p99")
        ax.plot(s.budget_us, s.hp_p95, color=ORANGE, lw=2, marker="o", ms=5, label="HP p95")
        if ide is not None:
            ax.axhline(ide.loc[HP_OF[combo], "hp_p99"], color=BLUE, lw=1, ls="--")
            ax.axhline(ide.loc[HP_OF[combo], "hp_p95"], color=ORANGE, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("BE budget DUR_THRESHOLD (µs, log)")
        ax.set_title(COMBO_LABEL[combo], fontsize=9)
    axes[0].set_ylabel("HP latency (ms)\ndashed = ideal")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/sweep_latency.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, combo in zip(axes, COMBOS):
        s = d[d.combo == combo]
        norm = alone.loc[BE_OF[combo]] if alone is not None else 1
        ax.plot(s.budget_us, s.be_tput / norm, color=BLUE, lw=2, marker="o", ms=5)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("BE budget DUR_THRESHOLD (µs, log)")
        ax.set_title(COMBO_LABEL[combo], fontsize=9)
    axes[0].set_ylabel("BE throughput / BE alone")
    fig.tight_layout()
    fig.savefig(f"{FIG}/sweep_tput.png", dpi=160)
    plt.close(fig)

    md = ["| Workload | budget (µs) | HP p95 (ms) | HP p99 (ms) | BE it/s |", "|---|---|---|---|---|"]
    for combo in COMBOS:
        for _, r in d[d.combo == combo].iterrows():
            md.append(f"| {combo} | {r.budget_us:g} | {r.hp_p95:.2f} | {r.hp_p99:.2f} | {r.be_tput:.2f} |")
    open(f"{RES}/sweep_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def adapt_fig(tag="adapt"):
    """Timeline for the phased-load experiment: static budgets vs. adaptive."""
    runs = {}
    for f in glob.glob(f"{RES}/{tag}/*/*/hp_log.csv"):
        key = f.split(f"/{tag}/")[1].rsplit("/", 1)[0]
        runs[key] = pd.read_csv(f)
    if not runs:
        print("no adaptive runs")
        return
    combos = sorted({k.split("/")[1].rsplit("_r", 1)[0] for k in runs})
    LBL = {"static_default": "static default (budget 160/100 µs, SM 46)",
           "static_aggressive": "static aggressive (3 ms, SM 46)",
           "static_conservative": "static conservative (25 µs, SM 0)",
           "orion_adapt": "adaptive (A), start = default",
           "adapt_from_aggressive": "adaptive (A), start = aggressive"}
    COL = {"static_default": "#8a8a8a", "static_aggressive": ORANGE, "static_conservative": "#c8c8c8", "orion_adapt": BLUE,
           "adapt_from_aggressive": AQUA}
    for combo in combos:
        keys = [f"{n}/{combo}_r0" for n in LBL if f"{n}/{combo}_r0" in runs]
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.6, 1.6]})
        for k in keys:
            n = k.split("/")[0]
            d = runs[k]
            roll = d.service_ms.rolling(25, min_periods=5).quantile(0.95)
            lw = 2.2 if n in ("orion_adapt", "adapt_from_aggressive") else 1.4
            a1.plot(d.time_s, roll, color=COL[n], lw=lw, label=LBL[n])
            a2.plot(d.time_s, d.budget_ns / 1000, color=COL[n], lw=lw)
            if "sm_threshold" in d:
                a3.plot(d.time_s, d.sm_threshold, color=COL[n], lw=lw)
        res = json.load(open(glob.glob(f"{RES}/{tag}/orion_adapt/{combo}_r0/result.json")[0]))
        slo = res["params"]["slo_ms"]
        a1.axhline(slo, color="#ec4647", lw=1.2, ls="--")
        a1.text(0, slo, f" SLO {slo:g} ms", color=TEXT, va="bottom", fontsize=8)
        for ax in (a1, a2, a3):
            for t0, t1 in HIGH_PHASES:
                ax.axvspan(t0, t1, color="#f2f2f2", zorder=0)
        a1.set_ylabel("HP service time\nrolling p95 (ms)")
        a1.legend(loc="upper left", fontsize=8)
        a1.set_title(f"{COMBO_LABEL[combo].replace(chr(10), ' / ')} — 20 → 100 → 20 rps (shaded = 100 rps)")
        a2.set_yscale("log")
        a2.set_ylabel("BE budget\n(µs, log)")
        a3.set_ylabel("BE SM cap\nwhile HP runs")
        a3.set_xlabel("time since HP start (s)")
        fig.tight_layout()
        fig.savefig(f"{FIG}/{tag}_{combo}_timeline.png", dpi=160)
        plt.close(fig)

    # summary table
    rows = []
    for k, d in runs.items():
        system_dir, run = k.split("/")
        res = json.load(open(f"{RES}/{tag}/{k}/result.json"))
        slo = json.load(open(glob.glob(f"{RES}/{tag}/orion_adapt/{run}/result.json")[0]))["params"]["slo_ms"]
        rows.append({"run": run, "system": system_dir, "svc_p95": d.service_ms.quantile(0.95),
                     "slo_viol_%": 100 * (d.service_ms > slo).mean(), "slo": slo,
                     "hp_p99_client": res["hp"]["p99_latency"], "be_tput": res["be"]["throughput"]})
    t = pd.DataFrame(rows)
    t["combo"] = t.run.str.rsplit("_r", n=1).str[0]
    order = {n: i for i, n in enumerate(["static_default", "static_aggressive", "static_conservative", "orion_adapt", "adapt_from_aggressive"])}
    g = t.groupby(["combo", "system"]).agg(
        slo=("slo", "first"), svc_p95=("svc_p95", "mean"), viol=("slo_viol_%", "mean"), viol_sd=("slo_viol_%", "std"),
        p99=("hp_p99_client", "mean"), be=("be_tput", "mean"), be_sd=("be_tput", "std"), n=("run", "count")).reset_index()
    g["o"] = g.system.map(order).fillna(9)
    g = g.sort_values(["combo", "o"])
    sd = lambda v: "" if not np.isfinite(v) else f" ± {v:.1f}"
    md = ["| Workload | System | SLO (ms) | service p95 (ms) | % requests over SLO | client p99 (ms) | BE it/s | runs |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        bsd = "" if not np.isfinite(r.be_sd) else f" ± {r.be_sd:.2f}"
        md.append(f"| {r.combo} | {r.system} | {r.slo:g} | {r.svc_p95:.2f} | {r.viol:.1f}{sd(r.viol_sd)} | {r.p99:.2f} | {r.be:.2f}{bsd} | {r.n} |")
    open(f"{RES}/{tag}_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


HIGH_PHASES = []
if __name__ == "__main__":
    what = sys.argv[1]
    if what == "main":
        main_fig()
    elif what == "sweep":
        sweep_fig()
    elif what.startswith("adapt"):
        # phase boundaries of arrivals_phased.json (seconds since HP start)
        arr = json.load(open(f"{ORION}/experiments/arrivals_phased.json"))[10:]
        c = np.cumsum(arr)
        HIGH_PHASES.append((c[299], c[299 + 1500]))
        adapt_fig(what)
