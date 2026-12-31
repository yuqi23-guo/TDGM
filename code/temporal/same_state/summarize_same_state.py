import csv
import json
import math
import pathlib
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = pathlib.Path(__file__).resolve().parent
ROOT = BASE / "results"
OUT = ROOT / "summary"
OUT.mkdir(exist_ok=True)


def load():
    finals = []
    traces = []
    for block in sorted(ROOT.glob("p*_s*_a*")):
        if not (block / "COMPLETE.json").exists():
            continue
        rows = list(csv.DictReader(open(block / "results.csv")))
        for r in rows:
            r["block"] = block.name
            finals.append(r)
        for d in sorted(block.glob("k*_*")):
            f = d / "trace.csv"
            if not f.exists():
                continue
            stage, branch = d.name.split("_", 1)
            stage = int(stage[1:])
            for row in csv.DictReader(open(f)):
                row.update(block=block.name, stage=stage, branch=branch)
                traces.append(row)
    return pd.DataFrame(finals), pd.DataFrame(traces)


def numeric(df, cols):
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def cluster_ci(df, value, seed=2701, reps=5000):
    q = df.groupby("pocket_index", as_index=False)[value].mean()[value].dropna().to_numpy()
    if len(q) == 0:
        return dict(mean=None, ci_low=None, ci_high=None, pockets=0)
    rng = np.random.default_rng(seed)
    boots = np.mean(q[rng.integers(0, len(q), size=(reps, len(q)))], axis=1)
    return dict(mean=float(q.mean()), ci_low=float(np.quantile(boots, .025)),
                ci_high=float(np.quantile(boots, .975)), pockets=int(len(q)))


def horizon_rows(t):
    chosen = []
    for (block, stage, branch), g in t.groupby(["block", "stage", "branch"]):
        g = g.sort_values("h")
        maxh = int(g["h"].max())
        targets = {"before": 0, "during1": 1, "end4": 4, "post1": 5, "post4": 8,
                   "post10": 14, "final": maxh}
        for name, h in targets.items():
            z = g[g["h"] == h]
            if len(z):
                row = z.iloc[0].to_dict()
                row["horizon"] = name
                chosen.append(row)
    return pd.DataFrame(chosen)


def main():
    finals, traces = load()
    finals = numeric(finals, [
        "pocket_index", "stage", "attempt", "actual_seed",
        "raw_pl_clash_atom_fraction", "raw_pl_clash_energy",
        "centered_final_coord_max_vs_base", "actual_cumulative_correction_norm",
        "actual_immediate_energy_drop_sum", "qed", "sa_raw",
    ])
    traces = numeric(traces, [
        "stage", "h", "k", "energy", "clash_atom_fraction",
        "internal_pair_rmsd_from_snapshot", "internal_pair_max_from_snapshot",
        "actual_correction_norm", "immediate_energy_drop",
        "model_correction_cosine",
    ])
    if finals.empty:
        raise RuntimeError("no completed blocks")
    # Frozen primary analysis uses attempts 0-1. Extra attempts remain sensitivity data.
    finals = finals[finals["attempt"] < 2].copy()
    # Metadata parsed from block id and final rows.
    meta = finals[finals.branch == "base_uninterrupted"][
        ["block", "pocket_index", "pocket", "seed_group", "attempt", "actual_seed"]
    ].drop_duplicates()
    traces = traces[traces["block"].isin(set(meta["block"]))].copy()
    traces = traces.merge(meta, on="block", how="inner")

    h = horizon_rows(traces)
    shadow = h[h.branch == "shadow"].copy()
    keys = ["block", "stage", "horizon"]
    metrics = ["energy", "clash_atom_fraction", "internal_pair_rmsd_from_snapshot",
               "internal_pair_max_from_snapshot"]
    sh = shadow[keys + metrics].rename(columns={m: m + "_shadow" for m in metrics})
    paired = h[h.branch.isin(["raw4", "matched4"])].merge(sh, on=keys, how="left")
    for m in metrics:
        paired["delta_" + m] = paired[m] - paired[m + "_shadow"]

    raw_final = finals[finals.branch == "raw4"][["block", "stage", "actual_cumulative_correction_norm"]]
    active = raw_final.assign(active=lambda x: x.actual_cumulative_correction_norm > 1e-12)[["block", "stage", "active"]]
    paired = paired.merge(active, on=["block", "stage"], how="left")

    ci_rows = []
    for subset_name, d0 in [("all", paired), ("active_raw", paired[paired.active == True])]:
        for (branch, stage, horizon), g in d0.groupby(["branch", "stage", "horizon"]):
            for m in metrics:
                value = "delta_" + m
                est = cluster_ci(g, value, seed=2701 + int(stage))
                ci_rows.append(dict(subset=subset_name, branch=branch, stage=int(stage),
                                    horizon=horizon, metric=m, **est))
    cis = pd.DataFrame(ci_rows)
    cis.to_csv(OUT / "paired_cluster_bootstrap.csv", index=False)
    paired.to_csv(OUT / "paired_horizon_rows.csv", index=False)
    finals.to_csv(OUT / "final_rows.csv", index=False)

    eligibility = active.merge(meta[["block", "pocket_index"]], on="block", how="left")
    elig_rows = []
    for stage, g in eligibility.groupby("stage"):
        est = cluster_ci(g.assign(active_float=g.active.astype(float)), "active_float", seed=3100 + int(stage))
        elig_rows.append(dict(stage=int(stage), **est, states=int(len(g)), active_states=int(g.active.sum())))
    elig = pd.DataFrame(elig_rows)
    elig.to_csv(OUT / "intervention_eligibility.csv", index=False)

    shadow_final = finals[finals.branch == "shadow"].copy()
    shadow_drift = shadow_final.groupby("stage").agg(
        n=("centered_final_coord_max_vs_base", "size"),
        median=("centered_final_coord_max_vs_base", "median"),
        maximum=("centered_final_coord_max_vs_base", "max"),
    ).reset_index()
    shadow_drift.to_csv(OUT / "shadow_numerical_drift.csv", index=False)

    final_pair = finals[finals.branch.isin(["raw4", "matched4", "shadow"])].pivot_table(
        index=["block", "pocket_index", "stage"], columns="branch",
        values=["raw_pl_clash_atom_fraction", "raw_pl_clash_energy", "connected", "qed"],
        aggfunc="first"
    )
    final_pair.to_csv(OUT / "final_paired_wide.csv")

    # Four-panel decision figure.
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    ax = ax.ravel()
    ax[0].errorbar(elig.stage, elig["mean"], yerr=[elig["mean"]-elig.ci_low, elig.ci_high-elig["mean"]],
                   marker="o", capsize=3, color="#315C8C")
    ax[0].set(title="Intervention eligibility", xlabel="generation progress (%)",
              ylabel="P(non-zero correction)", ylim=(-.03, 1.03))

    colors = {"end4": "#B5443C", "post10": "#D09A2D", "final": "#315C8C"}
    for hor in ["end4", "post10", "final"]:
        z = cis[(cis.subset == "all") & (cis.branch == "raw4") &
                (cis.metric == "energy") & (cis.horizon == hor)].sort_values("stage")
        if len(z):
            ax[1].plot(z.stage, z["mean"], marker="o", label=hor, color=colors[hor])
            ax[1].fill_between(z.stage, z.ci_low, z.ci_high, alpha=.15, color=colors[hor])
    ax[1].axhline(0, color="black", lw=.8)
    ax[1].set(title="Clash-energy effect vs shadow", xlabel="generation progress (%)",
              ylabel="paired delta (guided - shadow)")
    ax[1].legend(frameon=False)

    z = cis[(cis.subset == "all") & (cis.branch == "raw4") &
            (cis.metric == "internal_pair_rmsd_from_snapshot") &
            (cis.horizon == "end4")].sort_values("stage")
    if len(z):
        ax[2].errorbar(z.stage, z["mean"], yerr=[z["mean"]-z.ci_low, z.ci_high-z["mean"]],
                       marker="o", capsize=3, color="#6A4C93")
    ax[2].axhline(0, color="black", lw=.8)
    ax[2].set(title="Internal-geometry perturbation after 4 updates",
              xlabel="generation progress (%)", ylabel="paired RMSD delta (Å)")

    z = cis[(cis.subset == "all") & (cis.branch == "raw4") &
            (cis.metric == "clash_atom_fraction") &
            (cis.horizon == "final")].sort_values("stage")
    if len(z):
        ax[3].errorbar(z.stage, z["mean"], yerr=[z["mean"]-z.ci_low, z.ci_high-z["mean"]],
                       marker="o", capsize=3, color="#2A8C75")
    ax[3].axhline(0, color="black", lw=.8)
    ax[3].set(title="Final retained clash effect", xlabel="generation progress (%)",
              ylabel="paired clash-fraction delta")

    fig.suptitle("Same-state temporal intervention diagnosis", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "same_state_temporal_diagnosis.png", dpi=240)
    fig.savefig(OUT / "same_state_temporal_diagnosis.pdf")

    complete_blocks = int(meta.block.nunique())
    report = {
        "completed_blocks": complete_blocks,
        "pockets": int(meta.pocket_index.nunique()),
        "states_per_stage": int(len(active[active.stage == active.stage.min()])),
        "eligibility": elig.to_dict(orient="records"),
        "shadow_drift": shadow_drift.to_dict(orient="records"),
        "interpretation_boundary": [
            "Development causal diagnosis only; not held-out endpoint confirmation.",
            "All-state estimates are primary. Active-only estimates are conditional diagnostics.",
            "Pocket is the independent clustering unit.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
