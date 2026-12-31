# Data dictionary

All paths are relative to the repository root unless noted. CSV files are UTF-8.
Some archived summaries retain absolute paths from the original AutoDL workspace;
those columns are provenance only.

## results/

| File | Contents |
|---|---|
| `table1_main.csv` | Table 1: method, Vina, QED, SA, LogP, Lipinski, Diversity, MW. Seven rows. |
| `table1_sources.csv` | Source/attribution notes for each Table 1 row. |
| `table2_ablation.csv` | Table 2: condition, joint n, joint %, steric %, valid %, bond MAE (A), minPL (A), clash25, attempt-weighted QED. |
| `table2_ablation_verified.csv` | Table 2 recomputed from the common-protocol summary (same format). |
| `supp_table_s1.csv` | Efficiency ratios: path-length and active-update normalization, development and confirmation point estimates and 95% CIs. |
| `supp_table_s2.csv` | Wall-clock per-molecule timing: mean, median, and interquartile bounds for four guidance arms. |
| `supp_table_s3.csv` | Held-out confirmation: strong uniform vs window 0.035, difference, 95% CI. |
| `supp_table_s4.csv` | 100-pocket geometry and strain: PMDM/TDGM by molecule and by pocket, paired difference and 95% CI. |
| `supp_table_s5.csv` | Four representative docking cases: panel, compound, QED, Vina, bond MSE, contacts, H-bonds. |
| `docking_cases.csv` | The same four cases with the data folder name for each. |
| `figure2_data.csv` | Long-form Figure 2 source data: condition, metric, mean, 95% CI. |
| `figure3_matched_requests.csv` | Copy of the 1,728 matched per-request records used for Figure 3. |

Column conventions: `Joint` means valid and meeting both the minPL >= 2.0 A
distance criterion and the bond MAE <= 0.10 A criterion. `QED_aw` is
attempt-weighted QED, with failures counted as zero. Bond MAE uses evaluable
valid molecules; minPL and clash25 use available coordinates.

## data/pockets/

- `pmdm_valid100/manifest.csv`: 100 rows with `rel_pdb`, `rel_sdf`,
  `pdb_exists`, `sdf_exists`. The PDB files are the pocket10 inputs; the SDF
  files are the reference ligands.
- `pmdm_valid100/crossdocked_pocket10/<group>/`: one pocket PDB and one
  reference ligand SDF per group.
- `receptors_24/`: the 24 aligned rigid receptor PDBQT files used by the
  matched 24-group experiment.
- `pocket_list_100.txt`: the original ordered 100-pocket list (paths relative
  to the original PMDM data directory).

## data/structures/

- `pmdm_985/<pocket>/<ligand>.sdf`: 985 retained PMDM molecules.
- `tdgm_964/<pocket>/<ligand>.sdf`: 964 retained TDGM molecules.
- The retained sets are the molecules with archived Vina results in the
  original 100-pocket run. The identifier lists are in
  `data/geometry_100pocket/retained_ids/`.

## data/ablation_24groups/

### manifests/

- `manifest_20261210.tsv`: the frozen 24-group manifest as used on the cluster.
- `manifest_24groups_normalized.csv`: the same table with repository-relative
  paths.
- `pockets_stage1.tsv` and `pockets_stage1_normalized.tsv`: the 24-group
  pocket table (alias, group, pdb, pocket PDB, receptor PDBQT, ligand SDF,
  box center, maxT). The normalized version is suitable for `run_v2.py`.
- `pockets_dev.tsv`, `pockets_final_blind.tsv`: development and blind pocket
  manifests from the same study.

### common_protocol/

- `common_protocol_2026_attempts.csv`: 3,024 attempt records (7 methods x 24
  groups x 18 attempts). Columns: `method, alias, seed, attempt, status, valid,
  qed, bond, minpl, clash25, steric, joint`.
- `common_protocol_2026_group_metrics.csv`: per-method, per-group aggregates.
- `common_protocol_2026_summary.csv`: per-method, per-metric mean and 95% CI.
  The four TDGM rows correspond to Table 2.

### summary/

- `panel.csv`: 24 group aliases and their maxT values.
- `current24_group_means.csv`: 11 methods x 24 groups. Columns: `method, group,
  valid, steric, joint, qaw, bond, minpl, clash25`.
- `current24_summary.csv`: counts and aggregate means by method.
- `current24_paired.csv`: paired method contrasts with 95% CIs.
- `matched_requests.csv`: 1,728 per-request records for the four conditions
  (Uniform, Uniform with projection, Late without projection, TDGM). Columns:
  `pdb, seed, request, condition, valid, minPL_A, bond_MAE_A, steric, joint`.
- `jobs.csv`: job ledger for the 24-group runs.
- `denominators.csv`: denominators and aggregate endpoints by method.
- `observed24_counts.csv`: observed counts for the 24 groups.
- `observed24_deltas_pp.csv`, `contrasts.csv`, `discrete_bootstrap.csv`:
  paired contrasts and discrete bootstrap summaries.
- `telemetry_group_metrics_20261208.csv`, `telemetry.csv`: correction dose,
  conflict rate, and cosine telemetry.
- `factorial_metrics_20261208.json`: the full archived factorial metric
  record; `factorial_group_metrics_20261208.csv` and
  `factorial_contrasts_20261208.csv` are in `factorial/`.

### factorial/

- `factorial_group_metrics_20261208.csv`: 11 arms x 24 groups.
- `factorial_contrasts_20261208.csv`: archived contrasts.
- `factorial_metrics_20261208.json`: full metric record.
- `factorial_outputs_sha256_20261208.txt`: SHA-256 of the frozen factorial
  outputs.
- `telemetry_contrasts_20261208.csv`, `runtime_summary_20261208.csv`.

## data/geometry_100pocket/

### summary/

- `properties_all_1000.csv`: 4 models x 1,000 molecules. Columns include
  `model, pocket, sdf, ligand, QED, SA, SA_norm, Lipinski, LogP, MW, bond_mse,
  ligand_clash_rate, contact_ratio, clash_rate, center_dist_norm, min_pl_dist`.
- `physics_metrics_all_1000.csv`: 4 models x 1,000 molecules with UFF/MMFF
  strain, contact, clash, and distance metrics. The Table S4 MMFF indicator is
  `MMFF_strain_per_heavy > 100`.
- `vina_all_modes_results.csv`: score-only, local-only, and global Vina
  results for the same 4 models x 1,000 molecules.
- `summary_all_1000.csv`, `counts_all_1000.csv`: aggregate summaries and
  per-pocket counts.
- `vina_energy_summary_all_1000.csv`, `physics_robust_summary_4models.csv`:
  summary tables.

### retained_ids/

- `pmdm_985_vina_ids.txt`: 985 lines of `pocket/ligand_stdout.txt`.
- `tdgm_964_vina_ids.txt`: 964 lines of `pocket/ligand_stdout.txt`.

The path prefix before `_stdout.txt` gives the ligand ID; the parent directory
gives the pocket. These identifiers define the Table S4 molecule sets.

## data/temporal/

### same_state/

- `summary/final_paired_wide.csv`, `final_rows.csv`: per-state intervention
  outcomes.
- `summary/paired_horizon_rows.csv`: long-form paired horizon data.
- `summary/paired_cluster_bootstrap.csv`: pocket-cluster bootstrap summaries.
- `summary/stage_contrasts.csv`: stage contrasts.
- `summary/connectivity_cluster_bootstrap.csv`: connectivity bootstrap results.
- `summary/intervention_eligibility.csv`, `shadow_numerical_drift.csv`:
  eligibility and numerical control checks.
- `summary/summary.json`, `summary/DECISION_REPORT.md`.
- `raw/tdgm_same_state_primary_20260917.tar.gz`: full same-state archive.

### schedule/

- `clean_profile/clean_profile_summary.csv`: wall-clock timing.
- `clean_profile/efficiency_ratio_bootstrap.csv`: Table S1 ratios.
- `compare_summary/`: development-set comparison summaries.
- `confirm_summary/`: 50-pocket confirmation summaries.
- `strength_summary/`: window-strength confirmation summaries (Table S3).
- `grid_summary/`: window-strength grid summaries.
- `raw/`: the two original schedule/efficiency archives.

## data/direction/

- `metrics/arm_summary.csv`: per-arm property and geometry means (QED, SA,
  bond MSE, clash, minPL, Vina, etc.).
- `metrics/paired_pocket_bootstrap.csv`: paired pocket bootstrap contrasts.
- `metrics/per_molecule_metrics.csv`: per-molecule metrics, including docking.
- `metrics/docking_results.csv`: per-molecule Vina scores.
- `raw/tdgm_direction_factorial_20260922.tar.gz`: full archive.

## data/cases/

- `matched_requests/`: six matched requests (A-F) with `cases.csv`,
  `selection.csv`, `match_audit.csv`, and per-case SDF/MOL/PDB files.
  `cases.csv` columns include panel, pdb, folder, condition, seed, request,
  valid, minPL_A, bond_MAE_A, joint, nearest atoms, hashes, QED, clash25.
- `docking_cases/`: four cases used in Supplementary Table S5 and the docking
  case figure. Each case folder has the input SDF, docked SDF, docked ligand,
  receptor, complex PDB, Vina log, and interaction CSV. The interaction CSV
  columns are `type, lig_atom, lig_element, residue, protein_atom, distance`.
- `trajectory_tdgm096/`: TDGM c0096 trajectory frames
  (`c0096_3vrj/traj_pdb/*_frameXX_tYYY.pdb`), index CSV, and
  `analysis_figures` (selected frames, metric plots, temporal metrics CSV).
- `trajectory_pmdm096/`: the corresponding PMDM c0096 trajectory.

## code/analysis/v10/

An archived revision-10 verification and plotting package. It has its own
`data/` and `case_data/` copies so that its scripts run from that directory.
Its table numbering is specific to revision 10. Use
`code/analysis/verify_release.py` for the final manuscript mapping.
