#!/usr/bin/env python
"""
Collect results/*.jsonl of the FRUGAL-Muon grid into tables and figures.

  python scripts/muon/collect.py --results_dir results --out_dir report

Writes to out_dir:
  summary.csv, summary.md        one row per (lmo, p, B, lr, schedule), mean over seeds (+ std, n)
  heatmap_split.png / heatmap_shared.png   final val loss on p x B (p = 1 row = plain Muon at that lmo's lr)
  heatmap_split_minus_shared.png           final val(split) - val(shared); blue = split better
  curves_val_vs_tokens.png                 val loss vs tokens, one panel per B
  memory_vs_quality.png                    optimizer state (GB) vs final val, one panel per B
  report.md                                everything above in one page
Runs without a "final" record are shown as in progress (last eval is used and marked with *).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# palette (validated reference palette: categorical slots 1-2, blue sequential ramp, blue<->red diverging)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
LMO_COLOR = {"split": "#257de0", "shared": "#f47230", "muon": "#191919"}
LMO_MARKER = {"split": "o", "shared": "s", "muon": "D"}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # starts at step 250 (>= 2:1 on white)
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f58a8b", "#c22e2f"])

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def load(results_dir):
    rows, curves = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        cfg, evals, final = None, [], None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "config" in rec:
                    cfg = rec["config"]
                elif rec.get("final"):
                    final = rec
                elif "val_loss" in rec:
                    evals.append(rec)
        if cfg is None or not evals:
            continue
        lmo = "muon" if cfg["optimizer"] == "muon" or cfg["density"] >= 1.0 else cfg["lmo"]
        last = final or evals[-1]
        state = (last.get("state_gb") or {})
        key = dict(lmo=lmo, p=float(cfg["density"]), B=int(cfg["total_batch_size"]), lr=float(cfg["lr"]),
                   schedule=cfg["scheduler"], seed=int(cfg["seed"]))
        rows.append({
            **key, "run": os.path.basename(path)[:-6], "done": final is not None,
            "steps": last.get("update_step"), "tokens": last.get("tokens_seen"),
            "final_val": last["val_loss"], "best_val": min(e["val_loss"] for e in evals + ([final] if final else [])),
            "s_per_step": last.get("s_per_step_mean"), "peak_mem_gb": last.get("peak_mem_gb"),
            "state_gb": state.get("total"), "momentum_gb": state.get("momentum"),
            "projector_gb": state.get("projector"), "adamw_gb": state.get("adamw"),
        })
        for e in evals + ([final] if final else []):
            curves.append({**key, "tokens": e["tokens_seen"], "val_loss": e["val_loss"]})
    return pd.DataFrame(rows), pd.DataFrame(curves).drop_duplicates()


def summarize(df):
    keys = ["lmo", "p", "B", "lr", "schedule"]
    agg = df.groupby(keys).agg(
        final_val=("final_val", "mean"), final_val_std=("final_val", "std"), n_seeds=("seed", "nunique"),
        best_val=("best_val", "mean"), done=("done", "all"), steps=("steps", "max"), tokens=("tokens", "max"),
        s_per_step=("s_per_step", "mean"), peak_mem_gb=("peak_mem_gb", "max"), state_gb=("state_gb", "max"),
        momentum_gb=("momentum_gb", "max"), projector_gb=("projector_gb", "max"), adamw_gb=("adamw_gb", "max"),
    ).reset_index()
    # gap to plain Muon (p = 1) at the same B and lr
    muon = agg[agg.lmo == "muon"].set_index(["B", "lr", "schedule"])["final_val"]
    agg["vs_muon"] = [r.final_val - muon.get((r.B, r.lr, r.schedule), np.nan) for r in agg.itertuples()]
    return agg.sort_values(["schedule", "lmo", "B", "p"])


def grid_for(agg, lmo, schedule):
    """p x B matrix of final val for one lmo; the p = 1 row is the Muon run at that lmo's lr."""
    sub = agg[(agg.lmo == lmo) & (agg.schedule == schedule)]
    if sub.empty:
        return None, None
    lr = sub.lr.mode().iloc[0]
    muon = agg[(agg.lmo == "muon") & (agg.schedule == schedule)]
    muon = muon[np.isclose(muon.lr, lr)] if (np.isclose(muon.lr, lr)).any() else muon
    both = pd.concat([sub, muon.assign(lmo=lmo)])
    g = both.pivot_table(index="p", columns="B", values="final_val", aggfunc="mean")
    done = both.pivot_table(index="p", columns="B", values="done", aggfunc="all")
    return g.sort_index(), done.reindex_like(g)


def draw_heatmap(mat, done, title, path, diverging=False):
    fig, ax = plt.subplots(figsize=(1.3 * mat.shape[1] + 2.2, 0.6 * mat.shape[0] + 1.6))
    vals = mat.values.astype(float)
    if diverging:
        lim = np.nanmax(np.abs(vals)) or 1e-3
        im = ax.imshow(vals, cmap=DIV_CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    else:  # lower loss = darker blue
        im = ax.imshow(vals, cmap=LinearSegmentedColormap.from_list("s", SEQ[::-1]), aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [str(c) for c in mat.columns])
    ax.set_yticks(range(mat.shape[0]), [f"{i:g}" for i in mat.index])
    ax.set_xlabel("batch size B (sequences of 256 tokens)")
    ax.set_ylabel("density p")
    ax.grid(False)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=TEXT2)
                continue
            if diverging:
                dark = abs(v) > 0.6 * (np.nanmax(np.abs(vals)) or 1)
            else:
                dark = (v - lo) / ((hi - lo) or 1) < 0.45
            star = "" if done is None or bool(done.values[i, j]) else "*"
            ax.text(j, i, f"{v:+.4f}{star}" if diverging else f"{v:.4f}{star}", ha="center", va="center",
                    color="#ffffff" if dark else TEXT, fontsize=9)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.outline.set_visible(False)
    cb.set_label("split − shared (val loss)" if diverging else "final val loss")
    ax.set_title(title, loc="left", color=TEXT)
    fig.savefig(path)
    plt.close(fig)


def draw_curves(curves, schedule, path):
    c = curves[curves.schedule == schedule]
    Bs = sorted(c.B.unique())
    ps = sorted(c.p.unique())
    pcolor = {p: ORDINAL[min(i, len(ORDINAL) - 1)] for i, p in enumerate(ps)}
    fig, axes = plt.subplots(1, len(Bs), figsize=(4.2 * len(Bs), 3.8), sharey=True, squeeze=False)
    for ax, B in zip(axes[0], Bs):
        cb = c[c.B == B]
        for (lmo, p, lr), g in cb.groupby(["lmo", "p", "lr"]):
            g = g.groupby("tokens").val_loss.mean().reset_index().sort_values("tokens")
            g = g[g.tokens > 0]  # step-0 eval of the pretrained model squashes the axis
            ls = {"split": "-", "shared": "--", "muon": ":"}[lmo]
            ax.plot(g.tokens / 1e6, g.val_loss, ls=ls, lw=2, color=pcolor[p] if lmo != "muon" else TEXT,
                    marker=LMO_MARKER[lmo], ms=4, label=f"{lmo} p={p:g}" + (f" lr={lr:g}" if lmo == "muon" else ""))
        ax.set_title(f"B = {B}", loc="left", color=TEXT)
        ax.set_xlabel("train tokens (M)")
    axes[0][0].set_ylabel("val loss")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)), bbox_to_anchor=(0.5, 1.12))
    fig.text(0.0, -0.04, "solid = split, dashed = shared, dotted = Muon (p = 1); color = density p (darker = larger)",
             color=TEXT2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def draw_memory(agg, schedule, path):
    a = agg[(agg.schedule == schedule) & agg.state_gb.notna()]
    Bs = sorted(a.B.unique())
    fig, axes = plt.subplots(1, len(Bs), figsize=(4.2 * len(Bs), 3.6), sharey=True, squeeze=False)
    for ax, B in zip(axes[0], Bs):
        sb = a[a.B == B]
        muon = sb[sb.lmo == "muon"]
        for lmo in ("split", "shared"):
            g = pd.concat([sb[sb.lmo == lmo], muon[np.isclose(muon.lr, sb[sb.lmo == lmo].lr.mode().iloc[0])]
                           if (sb.lmo == lmo).any() else muon.iloc[:0]]).sort_values("p")
            if g.empty:
                continue
            ax.plot(g.state_gb, g.final_val, color=LMO_COLOR[lmo], lw=2, marker=LMO_MARKER[lmo], ms=8,
                    mec=SURFACE, mew=2, label=lmo)
            for r in g.itertuples():
                ax.annotate(f"p={r.p:g}", (r.state_gb, r.final_val), textcoords="offset points",
                            xytext=(6, 4), fontsize=8, color=TEXT2)
        ax.set_title(f"B = {B}", loc="left", color=TEXT)
        ax.set_xlabel("optimizer state (GB)")
    axes[0][0].set_ylabel("final val loss")
    axes[0][0].legend(loc="best")
    fig.savefig(path)
    plt.close(fig)


def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(v) if pd.notna(v) else "–"
                                       for c, v in zip(cols, r)) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="report")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    runs, curves = load(a.results_dir)
    if runs.empty:
        raise SystemExit(f"no runs with config + eval records in {a.results_dir}")
    agg = summarize(runs)
    agg.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
    runs.to_csv(os.path.join(a.out_dir, "runs.csv"), index=False)

    cols = ["lmo", "p", "B", "lr", "final_val", "final_val_std", "n_seeds", "best_val", "vs_muon", "steps",
            "s_per_step", "peak_mem_gb", "state_gb", "done"]
    fmt = {"final_val": "{:.4f}", "final_val_std": "{:.4f}", "best_val": "{:.4f}", "vs_muon": "{:+.4f}",
           "s_per_step": "{:.3f}", "peak_mem_gb": "{:.2f}", "state_gb": "{:.3f}", "lr": "{:g}", "p": "{:g}"}
    report = ["# FRUGAL-Muon grid report", "",
              f"{len(runs)} runs ({int(runs.done.sum())} finished). `*` in figures = still running "
              "(last eval shown). vs_muon = final val − plain Muon (p = 1) at the same B and lr.", ""]
    for sched in sorted(agg.schedule.unique()):
        report += [f"## Schedule: {sched}", ""]
        mats = {}
        for lmo in ("split", "shared"):
            mat, done = grid_for(agg, lmo, sched)
            if mat is None:
                continue
            mats[lmo] = mat
            fn = f"heatmap_{lmo}_{sched}.png"
            draw_heatmap(mat, done, f"{lmo}: final val loss ({sched})", os.path.join(a.out_dir, fn))
            report += [f"![{lmo}]({fn})", ""]
        if len(mats) == 2:
            diff = mats["split"] - mats["shared"]
            diff = diff.drop(index=[p for p in diff.index if p >= 1.0], errors="ignore")  # p=1 split == shared
            fn = f"heatmap_split_minus_shared_{sched}.png"
            draw_heatmap(diff, None, f"split − shared ({sched}); < 0 = split better", os.path.join(a.out_dir, fn),
                         diverging=True)
            report += [f"![diff]({fn})", ""]
        fn = f"curves_val_vs_tokens_{sched}.png"
        draw_curves(curves, sched, os.path.join(a.out_dir, fn))
        report += [f"![curves]({fn})", ""]
        fn = f"memory_vs_quality_{sched}.png"
        draw_memory(agg, sched, os.path.join(a.out_dir, fn))
        report += [f"![memory]({fn})", "", md_table(agg[agg.schedule == sched], cols, fmt), ""]
    with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
        f.write(md_table(agg, ["schedule"] + cols, fmt) + "\n")
    with open(os.path.join(a.out_dir, "report.md"), "w") as f:
        f.write("\n".join(report))
    print(f"{len(runs)} runs -> {a.out_dir}/report.md")


if __name__ == "__main__":
    main()
