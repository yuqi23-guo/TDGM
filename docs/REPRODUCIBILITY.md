# Reproducibility guide

## 1. Verify the released tables

```bash
python -m pip install -r requirements-analysis.txt
python code/analysis/verify_release.py
```

The verifier checks:

- Table 2 against `data/ablation_24groups/common_protocol/`, including an
  independent group-by-group aggregation of the 3,024 attempt records.
- Supplementary Tables S1-S3 against the archived temporal/matched-budget
  summaries.
- Supplementary Table S4 against the retained 985 PMDM and 964 TDGM structures.
- Supplementary Table S5 contacts and hydrogen-bond counts against the case
  interaction files.
- Structural counts: 100 pockets, 985 + 964 retained structures, 1,728 matched
  requests, and 3,024 common-protocol attempts.

Table 1 is checked for shape only. See [PROVENANCE.md](PROVENANCE.md) for its
scope.

## 2. Regenerate Table 2 from the attempt-level records

The four TDGM conditions are rows of the common-protocol summary. The verifier
implements the same group-level aggregation:

1. For each method and each of the 24 groups, compute the per-group mean of
   validity, steric yield, joint feasibility, attempt-weighted QED, bond MAE,
   minPL, and clash25.
2. Average the 24 group means to obtain the method-level estimate.

This reproduces the values in `results/table2_ablation.csv`. The archived
aggregation script is
`code/tdgm/experiments/v2/benchmark_2026/aggregate_common_20261210.py`. It was
written for the AutoDL workspace and reads baseline metric files from
`/root/autodl-tmp/diffsbdd_stage1` and `/root/autodl-tmp/molpilot`. The frozen
attempt-level records and the resulting summaries are included here, so the
baseline files are not required for the verification step.

## 3. Regenerate Supplementary Table S4

The retained sets are defined by:

- `data/geometry_100pocket/retained_ids/pmdm_985_vina_ids.txt`
- `data/geometry_100pocket/retained_ids/tdgm_964_vina_ids.txt`

Each line is `pocket/ligand_stdout.txt`. The corresponding SDFs are in
`data/structures/pmdm_985/` and `data/structures/tdgm_964/`. The per-molecule
geometry, clash, and MMFF-strain values are in
`data/geometry_100pocket/summary/physics_metrics_all_1000.csv`. The "by
molecule" columns average over molecules; the "by pocket" columns average the
per-pocket means. The paired difference is computed over paired pocket means.
`verify_release.py` performs these steps.

## 4. Sample with the original 100-pocket protocol

```bash
cd code/tdgm_original
conda env create -f mol.yml
conda activate mol
# Place the PMDM checkpoint at a local path, e.g. /data/checkpoints/500.pt.
# Verify its SHA-256 against docs/CHECKPOINT.md.
python sample_for_pdb.py \
  --ckpt /data/checkpoints/500.pt \
  --pdb_path /path/to/pocket10.pdb \
  --num_samples 3 --num_atom 20 --batch_size 1 \
  --save_sdf True --clip 1.0 --n_steps 100 \
  --sampling_type generalized --eta 1.0 \
  --grad_mode projected --atom_prior_scale 1.0 \
  --guidance_scale 0.01 --guidance_start 0 --guidance_end 999 \
  --temporal_guidance_type uniform --physics_energy_type four_term \
  --lambda_bond 1.5 --lambda_clash 2.0 --lambda_pl_clash 4.0 \
  --lambda_pocket 0.4 --lambda_center 0.5 \
  --late_geom_boost 3.0 --late_attr_scale 0.1 \
  --bond_target 1.5 --ligand_clash_cutoff 1.2 --pocket_sigma 1.0 \
  --guidance_norm_clip 3.0 --guidance_projection mixed_stage \
  --mix_alpha 0.5 --mix_alpha_early 0.6 \
  --mix_alpha_middle 0.4 --mix_alpha_late 0.0
```

This is the sampling configuration documented in the archived package. The
original-protocol direction experiment is under
`code/tdgm_original/experiments/direction_factorial/`. The receptor
preparation environment is specified by
`code/tdgm_original/evaluation/env_adt.yml`. Docking requires QuickVina 2 or
AutoDock Vina, Open Babel, and the paths described in the original scripts.

The full 10,000-candidate original-protocol archive is not part of this
release. The 985/964 retained structures included here are the inputs to
Table S4.

## 5. Sample with the unified 24-group protocol

```bash
cd code/tdgm
conda env create -f mol.yml
conda activate mol
```

The main entry point is `sample_for_pdb.py`. The matched ablation runner is
`experiments/v2/run_v2.py`. Before running, edit the workspace constants at
the top of that file:

```python
ROOT = Path(__file__).resolve().parents[2]   # code/tdgm
PY = "<path-to-your-mol-environment-python>"
```

Place the checkpoint at `code/tdgm/checkpoints/500.pt` (or edit the
`--ckpt` argument in `run_one`). Use the normalized 24-group manifest and the
four arms of Table 2:

```bash
python experiments/v2/run_v2.py \
  --manifest ../../data/ablation_24groups/manifests/pockets_stage1_normalized.tsv \
  --arms T7_uniform_raw,T1_eq,T6_late_raw,T4_late \
  --seeds 2021,2022,2023 --num-samples 6 --workers 4 \
  --out experiments/v2/status.csv
```

Arm mapping:

| Runner arm | Table 2 row |
|---|---|
| `T7_uniform_raw` | Uniform, raw |
| `T1_eq` | Uniform, projected |
| `T6_late_raw` | Late, raw |
| `T4_late` | Late, projected (TDGM) |

The included `common_protocol_2026_attempts.csv` is the frozen attempt-level
record of this design. The evaluation entry points are under
`experiments/v2/benchmark_2026/`; they contain workspace-specific absolute
paths and should be adapted before rerunning. The analysis of the factorial
metrics is `experiments/v2/factorial_analysis_20261208.py`.

## 6. Temporal, direction, and case analyses

- Same-state persistence: `code/temporal/same_state/` and
  `data/temporal/same_state/`.
- Matched-budget and window-strength confirmation:
  `code/temporal/schedule/` and `data/temporal/schedule/`.
- Direction filtering: `code/temporal/direction/` and `data/direction/`.
- Docking and trajectory cases: `code/cases/` and `data/cases/`.

These scripts were archived from the working AutoDL runs and retain some
workspace-specific absolute paths. The extracted summaries and the raw archives
are included, so the released table values can be checked without rerunning the
original jobs.

## 7. Archived revision-10 checks

The `code/analysis/v10/` directory contains the earlier verification and
plotting scripts with their own data copies. From that directory:

```bash
cd code/analysis/v10
python verify.py
python matched.py
python verify_cases.py
python check_design.py --replay
```

These check the 24-group matched experiment, the six case requests, and the
frozen factorial contrasts. Their output uses the revision-10 table numbering;
see [PROVENANCE.md](PROVENANCE.md).
