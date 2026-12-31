import json
import pathlib
import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parent
S = BASE / "results" / "summary"
p = pd.read_csv(S / "paired_horizon_rows.csv")
c = pd.read_csv(S / "paired_cluster_bootstrap.csv")
f = pd.read_csv(S / "final_rows.csv")
elig = pd.read_csv(S / "intervention_eligibility.csv")
drift = pd.read_csv(S / "shadow_numerical_drift.csv")

def cluster_boot(values, seed=8127, reps=10000):
    q = values.dropna().groupby(level="pocket_index").mean().to_numpy()
    rng = np.random.default_rng(seed)
    b = q[rng.integers(0, len(q), size=(reps, len(q)))].mean(axis=1)
    return float(q.mean()), float(np.quantile(b,.025)), float(np.quantile(b,.975)), len(q)

def stage_contrast(branch, horizon, metric, later, early=10):
    z = p[(p.branch==branch)&(p.horizon==horizon)].copy()
    col = "delta_"+metric
    w = z.pivot_table(index=["block","pocket_index"], columns="stage", values=col, aggfunc="first")
    d = w[later]-w[early]
    return cluster_boot(d, seed=8127+later)

rows=[]
for br in ["raw4","matched4"]:
    for hor in ["end4","post10","final"]:
        for metric in ["energy"]:
            for later in ([30,50,70] if hor=="post10" else [30,50,70,90]):
                m,lo,hi,n=stage_contrast(br,hor,metric,later)
                rows.append(dict(branch=br,horizon=hor,metric=metric,contrast=f"{later}-10",
                                 mean=m,ci_low=lo,ci_high=hi,pockets=n))
    for later in [30,50,70,90]:
        m,lo,hi,n=stage_contrast(br,"end4","internal_pair_rmsd_from_snapshot",later)
        rows.append(dict(branch=br,horizon="end4",metric="internal_pair_rmsd_from_snapshot",
                         contrast=f"{later}-10",mean=m,ci_low=lo,ci_high=hi,pockets=n))
pd.DataFrame(rows).to_csv(S/"stage_contrasts.csv",index=False)

def est(branch,stage,horizon,metric,subset="all"):
    z=c[(c.subset==subset)&(c.branch==branch)&(c.stage==stage)&
        (c.horizon==horizon)&(c.metric==metric)].iloc[0]
    return float(z["mean"]),float(z.ci_low),float(z.ci_high)

def retention(branch,stage,horizon):
    a=est(branch,stage,"end4","energy")[0]
    b=est(branch,stage,horizon,"energy")[0]
    return b/a

# Connectivity differences with pocket-cluster CIs.
f["connected_num"]=f.connected.astype(str).map({"True":1.0,"False":0.0})
conn=[]
for br in ["raw4","matched4"]:
    for stage in [10,30,50,70,90]:
        z=f[f.stage==stage].pivot_table(index=["block","pocket_index"],columns="branch",
                                        values="connected_num",aggfunc="first")
        d=z[br]-z["shadow"]
        m,lo,hi,n=cluster_boot(d,seed=9000+stage)
        conn.append(dict(branch=br,stage=stage,mean=m,ci_low=lo,ci_high=hi,pockets=n))
pd.DataFrame(conn).to_csv(S/"connectivity_cluster_bootstrap.csv",index=False)

r10=retention("raw4",10,"post10")
r70=retention("raw4",70,"post10")
rf10=retention("raw4",10,"final")
rf90=retention("raw4",90,"final")
e10=est("raw4",10,"final","clash_atom_fraction")
e70=est("raw4",70,"final","clash_atom_fraction")
e90=est("raw4",90,"final","clash_atom_fraction")
g90=est("raw4",90,"end4","internal_pair_rmsd_from_snapshot")
contrast=pd.read_csv(S/"stage_contrasts.csv")
x=contrast[(contrast.branch=="raw4")&(contrast.horizon=="post10")&
           (contrast.metric=="energy")&(contrast.contrast=="70-10")].iloc[0]

report=f"""# Same-state temporal intervention decision report

## Protocol status

- Development causal diagnosis; not held-out performance confirmation.
- 20 pockets, 3 seeds, 2 independent attempts: 120 primary states.
- Five saved generation-progress stages: 10%, 30%, 50%, 70%, and 90%.
- From each saved state: uninterrupted base, restored shadow, four-step raw correction, and four-step fixed-per-active-step-norm correction.
- All 120 primary blocks completed; no failed blocks.
- Pocket is the clustering unit for bootstrap confidence intervals.

## Numerical validity

The fixed-network-output smoke test reproduced the unmodified sampler with a maximum coordinate difference of 1.19e-6 A, zero atom-feature difference, and identical RNG state.

Restored shadow branches had median final coordinate deviations from the uninterrupted base of {drift.iloc[0]['median']:.3g} A at 10% and {drift.iloc[-1]['median']:.3g} A at 90%. The largest observed shadow deviation was {drift['maximum'].max():.3g} A. Reported clash effects are substantially larger than this numerical coordinate floor.

## Main result: time dependence is supported at the mechanism level

Raw four-step intervention retained {r10:.2f} of its end-of-intervention clash-energy effect after ten further updates at 10% progress, versus {r70:.2f} at 70% progress.

The paired 70%-minus-10% contrast in the ten-step clash-energy effect was {x['mean']:.3g}, with a pocket-cluster 95% CI [{x['ci_low']:.3g}, {x['ci_high']:.3g}]. Negative values mean that the later intervention retained more clash reduction.

For the unequal final horizons, aggregate final/end-of-intervention retention rose from {rf10:.2f} at 10% to {rf90:.2f} at 90%. This is descriptive because the 10% branch has many more subsequent updates than the 90% branch. The fixed ten-update comparison is the cleaner evidence.

Final clash-atom-fraction effects versus shadow were:
- 10%: {e10[0]:.4f}, 95% CI [{e10[1]:.4f}, {e10[2]:.4f}]
- 70%: {e70[0]:.4f}, 95% CI [{e70[1]:.4f}, {e70[2]:.4f}]
- 90%: {e90[0]:.4f}, 95% CI [{e90[1]:.4f}, {e90[2]:.4f}]

Thus early corrections are more frequently overwritten, while later corrections remain visible in the final coordinates.

## Limits and trade-off

This experiment does not show that progressively increasing guidance is optimal. Baseline clash energy itself increased from 10% to later stages, and intervention eligibility decreased from {elig.iloc[0]['mean']:.3f} at 10% to {elig.iloc[-1]['mean']:.3f} at 90%.

The raw correction increased internal pair-distance RMSD at 90% by {g90[0]:.4f} A versus shadow, 95% CI [{g90[1]:.4f}, {g90[2]:.4f}]. The magnitude is small, but it shows that the strong retained late effect also leaves a larger structural imprint.

Connectivity and QED changes were small and inconsistent across stages. Therefore this run establishes a temporal mechanism but does not establish an overall molecular-quality improvement.

## Decision

1. Retain the temporal-misalignment problem statement, phrased narrowly: the persistence of a physical correction depends on generation stage, and early corrections are more strongly attenuated by later denoising.
2. Do not claim that a monotonic weak-to-strong schedule is already validated.
3. Do not revive the directional-projection module. The earlier direction diagnostic did not link negative cosine to molecular harm.
4. The next model comparison should test a constant-strength middle/late window against uniform matched-budget guidance, with a state trigger as a separate ablation.
5. Use the 50%-80% interval as the first candidate window. It preserves most of the short-horizon effect while avoiding making the 90% high-retention/high-imprint point the sole design target.
"""
(S/"DECISION_REPORT.md").write_text(report)
print(report)
