# TDGM unified 24-group protocol (v2)

This directory contains the unified-protocol TDGM implementation used for the
matched 2 x 2 timing-by-projection ablation (Table 2) and the 100-pocket
geometry/strain diagnostics (Table S4). It is based on the PMDM codebase; the
upstream PMDM README is included as `README_PMDM.md`.

## What is different from the original protocol

The unified implementation adds:

- `utils/tdgm_guidance_v2.py`: conflict-safe projection and schedule helpers
  (`conflict_safe` and `conflict_safe_equal_norm`).
- `utils/tdgm_two_stage.py`: optional two-stage placement/repair variant used
  in some exploratory runs.
- Temporal schedules selectable with `--v2_schedule uniform|equal_budget|window|once|two_stage`.
- Attempt-level evaluation and aggregation scripts under
  `experiments/v2/benchmark_2026/`.

The four Table 2 conditions correspond to the runner arms:

| Runner arm | Table 2 row |
|---|---|
| `T7_uniform_raw` | Uniform, raw |
| `T1_eq` | Uniform, projected |
| `T6_late_raw` | Late, raw |
| `T4_late` | Late, projected (TDGM) |

## Environment

```bash
conda env create -f mol.yml
conda activate mol
```

The checkpoint is `500.pt` (not included; see
[../../docs/CHECKPOINT.md](../../docs/CHECKPOINT.md)). For the matched runner,
place it at `checkpoints/500.pt` under this directory or edit the `--ckpt`
argument in `experiments/v2/run_v2.py`.

## Entry points

- `sample_for_pdb.py`: single-pocket sampling with the v2 schedules and
  projection modes.
- `sample_batch.py`: batch sampling interface.
- `models/epsnet/MDM_pocket_coor_shared.py`: PMDM reverse sampler with the
  TDGM guidance branch.
- `utils/physics_guidance.py` and `utils/tdgm_guidance_v2.py`: physical
  energy and guidance utilities.
- `experiments/v2/run_v2.py`: matched 24-group runner.
- `experiments/v2/factorial_analysis_20261208.py`: factorial analysis.
- `experiments/v2/benchmark_2026/`: attempt-level evaluation and aggregation.

## Matched 24-group run

The runner has workspace constants at the top of the file. Change `ROOT` to
this directory and `PY` to the Python executable of your `mol` environment:

```python
ROOT = Path(__file__).resolve().parents[2]   # code/tdgm
PY = "<path-to-your-mol-environment-python>"
```

Then, from `code/tdgm`:

```bash
python experiments/v2/run_v2.py \
  --manifest ../../data/ablation_24groups/manifests/pockets_stage1_normalized.tsv \
  --arms T7_uniform_raw,T1_eq,T6_late_raw,T4_late \
  --seeds 2021,2022,2023 --num-samples 6 --workers 4 \
  --out experiments/v2/status.csv
```

This is the design that produced 432 requested attempts per condition (24
groups x 3 seeds x 6 requests). The frozen attempt-level records are in
`../../data/ablation_24groups/common_protocol/`. The evaluation scripts
contain additional absolute paths from the original workspace; adapt them
before rerunning.

## Output scope

The included `data/` and `results/` directories contain the frozen outputs used
for the manuscript: the attempt-level records, group metrics, common-protocol
summary, retained structures, and per-molecule geometry metrics. The
verification script `../analysis/verify_release.py` checks the released tables.
