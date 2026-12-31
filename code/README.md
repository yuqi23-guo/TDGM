# Code overview

| Directory | Purpose |
|---|---|
| `tdgm_original/` | Original 100-pocket protocol sampler (Table 1 protocol) and the archived direction-filtering entry point. |
| `tdgm/` | Unified 24-group protocol implementation (v2). This is the sampler used for the matched 2 x 2 ablation (Table 2) and the 100-pocket geometry/strain diagnostics (Table S4). |
| `temporal/same_state/` | Matched-state intervention and persistence analysis. |
| `temporal/schedule/` | Matched-budget, window-strength, and wall-clock profiling scripts. |
| `temporal/direction/` | Direction-filtering factorial runner and evaluator. |
| `cases/` | Docking-case and trajectory rendering scripts. |
| `geometry/` | 100-pocket Vina and energy/strain evaluation scripts. |
| `analysis/` | `verify_release.py` for the released tables, plus the archived revision-10 verification package in `analysis/v10/`. |

The two sampler directories are separate implementations:

- `tdgm_original` corresponds to the original 100-pocket aggregate protocol
  reported in Table 1.
- `tdgm` corresponds to the unified protocol used for the matched 24-group
  experiment in Table 2 and the per-molecule geometry/strain analysis in
  Table S4.

Both use the PMDM base generator and a frozen checkpoint. See
[../docs/CHECKPOINT.md](../docs/CHECKPOINT.md).

Both packages retain some workspace-specific absolute paths from the original
AutoDL runs. The included frozen data in `../data/` are sufficient to verify the
released tables; rerunning the full sampling jobs requires adapting those paths.
