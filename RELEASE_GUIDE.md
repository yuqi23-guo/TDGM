# TDGM

**TDGM: Time-Dependent Directional Guidance for Pocket-Conditioned 3D Molecular Generation**

Peng Wang, Yuqi Guo, Yifan Chen, Yajie Meng, Li Wang, Hui Peng, and Xiangzheng Fu

This repository is the code and data release accompanying the Bioinformatics manuscript. It provides the TDGM sampler, the 100 CrossDocked2020-derived pockets used in the study, retained generated structures, the matched timing-by-projection experiment, the temporal and directional diagnostics, case structures, and machine-readable versions of the manuscript tables.

The base generator is [PMDM](https://github.com/Layne-Huang/PMDM) (Huang et al., 2024). TDGM adds test-time physical guidance without retraining the base network.

## Quick check

```bash
git clone https://github.com/yuqi23-guo/TDGM.git
cd TDGM
python -m pip install -r requirements-analysis.txt
python code/analysis/verify_release.py
```

`verify_release.py` checks Table 2 and Tables S1-S4 against the included data, verifies contact and hydrogen-bond counts for Table S5, and checks structure counts. For Table 1 it checks the row count and column names. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for the available records.

## Manuscript items and files

| Manuscript item | Machine-readable file | Source data in this repository | Reproduction status |
|---|---|---|---|
| Table 1, 7-method aggregate comparison | `results/table1_main.csv` | Original 100-pocket protocol; see provenance notes | Reported aggregate; original-protocol candidate archive not redistributed |
| Table 2, matched 2 x 2 ablation | `results/table2_ablation.csv` | `data/ablation_24groups/common_protocol/` | Regenerated and verified |
| Supplementary Table S1, efficiency ratios | `results/supp_table_s1.csv` | `data/temporal/schedule/clean_profile/` | Regenerated and verified |
| Supplementary Table S2, wall-clock profiling | `results/supp_table_s2.csv` | `data/temporal/schedule/clean_profile/` | Regenerated and verified |
| Supplementary Table S3, window-strength confirmation | `results/supp_table_s3.csv` | `data/temporal/schedule/strength_summary/` | Regenerated and verified |
| Supplementary Table S4, 100-pocket geometry and strain | `results/supp_table_s4.csv` | `data/geometry_100pocket/` and `data/structures/` | Regenerated from the retained 985 PMDM + 964 TDGM sets |
| Supplementary Table S5, representative docking cases | `results/supp_table_s5.csv` | `data/cases/docking_cases/` | Contact/H-bond counts verified |
| Figure 2 data | `results/figure2_data.csv` | `data/ablation_24groups/common_protocol/` | Regenerated |
| Figure 3 data | `results/figure3_matched_requests.csv` | `data/ablation_24groups/summary/matched_requests.csv`, `data/cases/matched_requests/` | Verified against the archived structures |
| Supplementary Figures S1-S3 source data | `data/temporal/` | Same-state and matched-budget archives | Included |
| Supplementary Figure S4 source data | `data/direction/` | Direction-filtering factorial archive | Included |
| Supplementary Figures S5-S7 source data | `data/cases/` | Docking cases and denoising trajectories | Included |

## Repository layout

```text
code/
  tdgm_original/        original 100-pocket protocol sampler (Table 1 protocol)
  tdgm/                 unified 24-group protocol implementation (Table 2, S4)
  temporal/             same-state, matched-budget, and direction experiment scripts
  cases/                docking-case and trajectory scripts
  geometry/             100-pocket Vina/energy evaluation scripts
  analysis/             release verification and archived revision-10 utilities
data/
  pockets/              100 pocket PDB/SDF inputs, 24 aligned receptors, manifests
  structures/           985 PMDM and 964 TDGM retained structures
  ablation_24groups/    24-group matched experiment, attempt-level data, summaries
  geometry_100pocket/   1000 generated molecules per model and per-molecule metrics
  temporal/             temporal-persistence and matched-budget summaries and archives
  direction/            direction-filtering summaries and archive
  cases/                matched requests, four docking cases, and trajectories
results/                manuscript tables and figure source data
docs/                   provenance, data dictionary, reproducibility, checkpoint notes
```

## Data at a glance

- **Pockets.** `data/pockets/pmdm_valid100/` contains the 100 CrossDocked2020-derived pocket PDB files and the corresponding reference ligand SDF files. `manifest.csv` lists the pairs. The 24 held-out groups and their aligned receptor PDBQT files are in `data/pockets/receptors_24/` and `data/ablation_24groups/manifests/manifest_24groups_normalized.csv`.
- **Retained structures.** `data/structures/pmdm_985/` and `data/structures/tdgm_964/` contain the 985 PMDM and 964 TDGM molecules used for the 100-pocket geometry and strain analysis (Supplementary Table S4). The identifiers are the molecules with archived Vina results in the original 100-pocket run.
- **Matched 24-group experiment.** `data/ablation_24groups/` contains the frozen 24-group manifest, the four-condition 2 x 2 data (432 attempts per condition), attempt-level records, group metrics, bootstrap summaries, and the matched per-request records used for Figure 3.
- **Temporal and directional diagnostics.** `data/temporal/` contains the same-state persistence and matched-budget scheduling summaries and raw archives. `data/direction/` contains the direction-filtering arm metrics and the raw archive.
- **Cases.** `data/cases/matched_requests/` contains the six matched-request structure sets used for Figure 3. `data/cases/docking_cases/` contains the four docking cases (TDGM-096-3, TDGM-091-9, TDGM-095-1, TDGM-093-9). `data/cases/trajectory_tdgm096/` and `trajectory_pmdm096/` contain the denoising frames and metrics for the trajectory in the supplement.

Some archived raw summaries retain absolute paths from the original AutoDL workspace (for example `/root/autodl-tmp/...`). These paths are provenance only and are not required for the included analyses.

## Model weights and external assets

The pretrained PMDM checkpoint used in the experiments is `500.pt` (61 MB), SHA-256:

```text
733bef7961e25ab077f9f9e7ee8d7dbe38a655c0c0e91a7ed38d589af17634f9
```

The checkpoint is **not** redistributed in this repository. It can be obtained from the PMDM release (Zenodo record 10630921, linked from the PMDM repository) or from the corresponding author; verify the SHA-256 above before use. See [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

The CrossDocked2020 source dataset is available from the cited source. The docked case structures also require a QuickVina 2 or AutoDock Vina executable, Open Babel, and, for receptor preparation, AutoDockTools. These executables are not redistributed here.

## Environment

The two sampler environments are specified by:

- `code/tdgm_original/mol.yml` (main environment) and `code/tdgm_original/evaluation/env_adt.yml` (receptor preparation)
- `code/tdgm/mol.yml` (unified-protocol environment)

Create the main environment with `conda env create -f mol.yml` and activate it with `conda activate mol`. The verification script only needs Python 3.10+, NumPy, and pandas. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the recommended order of checks.

## Reproduction notes

- **Table 2** is regenerated from `data/ablation_24groups/common_protocol/common_protocol_2026_summary.csv` and the attempt-level records.
- **Supplementary Table S4** is regenerated from the 985 PMDM and 964 TDGM structures using the per-molecule geometry, clash, and MMFF-strain metrics. The retained sets reproduce the manuscript values exactly (subject to rounding).
- **Table 1** reports the aggregate values in the manuscript. The rows for AR-SBDD, EDM, DiffSBDD, and DiffPharma are quoted from their original publications; the PMDM, MolPilot, and TDGM entries follow the original 100-pocket protocol. The original-protocol sampler is provided in `code/tdgm_original/`. The full 10,000-candidate original-protocol archive is not redistributed in this repository; the 985/964 retained structures included here are the ones used for the geometry and strain analysis.
- The matched 24-group experiment follows a different, fully rerun protocol from the original 100-pocket aggregate. See the manuscript's Methods for the distinction.

## License and third-party material

The TDGM-specific code and documentation are released under the MIT License (see [LICENSE](LICENSE)). The repository also contains PMDM-derived model modules and other third-party components; their attribution and terms are described in [NOTICE.md](NOTICE.md). Data derived from CrossDocked2020 remain subject to the original dataset terms.

## Contact

Corresponding author: Xiangzheng Fu, `fuxiangzheng@suat-sz.edu.cn`.

## Citation

If you use this repository, please cite the TDGM manuscript and the PMDM backbone. A ready-to-use citation record is provided in [CITATION.cff](CITATION.cff).
