# Provenance and reproduction status

This repository was assembled from the TDGM AutoDL workspace and the archived
experiment directories used for the Bioinformatics manuscript. The manuscript
tables were taken as the reference for column names, row labels, and reported
rounding.

## Item-by-item provenance

| Manuscript item | File | How the file was produced | Status |
|---|---|---|---|
| Table 1 | `results/table1_main.csv` | Values as reported in the manuscript. AR-SBDD, EDM, DiffSBDD, and DiffPharma are quoted from their original publications; PMDM, MolPilot, and TDGM follow the original 100-pocket protocol. | Reported aggregate. The original-protocol sampler is included; the full 10,000-candidate archive is not redistributed. |
| Table 2 | `results/table2_ablation.csv` | Rebuilt from `data/ablation_24groups/common_protocol/common_protocol_2026_summary.csv` and the attempt-level records. | Regenerated and verified by `code/analysis/verify_release.py`. |
| Supplementary Table S1 | `results/supp_table_s1.csv` | From `data/temporal/schedule/clean_profile/efficiency_ratio_bootstrap.csv`. | Regenerated and verified. |
| Supplementary Table S2 | `results/supp_table_s2.csv` | From `data/temporal/schedule/clean_profile/clean_profile_summary.csv`. | Regenerated and verified. |
| Supplementary Table S3 | `results/supp_table_s3.csv` | From `data/temporal/schedule/strength_summary/arm_summary.csv` and `paired_cluster_bootstrap.csv`. | Regenerated and verified. |
| Supplementary Table S4 | `results/supp_table_s4.csv` | Recomputed from the 985 PMDM and 964 TDGM retained structures and their per-molecule geometry, clash, and MMFF-strain metrics. | Regenerated and verified. Values match the manuscript after rounding. |
| Supplementary Table S5 | `results/supp_table_s5.csv` | QED, Vina, and bond MSE as reported; contacts and hydrogen bonds checked against the four case interaction files. | Contact/H-bond counts verified. |
| Figure 2 data | `results/figure2_data.csv` | From the common-protocol summary. | Regenerated. |
| Figure 3 data | `results/figure3_matched_requests.csv` | Copy of `data/ablation_24groups/summary/matched_requests.csv`; the displayed structures are in `data/cases/matched_requests/`. | Verified against the archived structures. |
| Supplementary Figure S1 data | `data/temporal/same_state/` | Same-state intervention summaries and raw archive. | Included. |
| Supplementary Figures S2-S3 data | `data/temporal/schedule/` | Matched-budget and window-strength summaries and raw archives. | Included. |
| Supplementary Figure S4 data | `data/direction/` | Direction-filtering arm summaries, per-molecule metrics, and raw archive. | Included. |
| Supplementary Figures S5-S7 data | `data/cases/` | Four docking cases and the TDGM/PMDM c0096 trajectory. | Included. |

## Table 1 scope

Table 1 is the 7-method aggregate comparison reported in the manuscript. The
paper describes the evaluation protocol as the original 100-pocket benchmark
with 100 generated molecules per pocket. The rows for AR-SBDD, EDM, DiffSBDD,
and DiffPharma are literature values from the cited papers; the PMDM, MolPilot,
and TDGM rows are the original-protocol entries. The original-protocol sampler,
including the composition prior and the earlier projection logic, is included
under `code/tdgm_original/`.

The full 10,000-candidate original-protocol archive was not present in the
AutoDL workspace used for this release and is therefore not redistributed.
The 985 PMDM and 964 TDGM structures included in `data/structures/` are the
retained molecules with archived Vina results. They are the inputs to the
100-pocket geometry and strain analysis (Supplementary Table S4), which they
reproduce exactly after rounding. They are not a substitute for the full
original-protocol candidate archive.

The 24-group matched experiment in Table 2 is a separate, fully rerun protocol.
It uses a different candidate budget (three seeds and six requests per group and
seed) and a unified evaluator, and it should not be conflated with the original
100-pocket aggregate. The manuscript's Methods distinguish the two.

## Exactness notes

- The retained 985/964 sets are defined by the archived Vina output identifiers
  in `data/geometry_100pocket/retained_ids/`. The identifier files list
  `pocket/ligand_stdout.txt` entries; the corresponding SDFs are in
  `data/structures/`.
- Table S4 uses the per-molecule metrics in
  `data/geometry_100pocket/summary/physics_metrics_all_1000.csv`. The
  "by molecule" columns average over molecules; the "by pocket" columns average
  pocket means and therefore weight pockets equally. The difference column is
  TDGM minus PMDM over paired pocket means.
- The confidence intervals in Tables S3 and S4 are taken from the manuscript's
  archived bootstrap summaries. The point estimates are recomputed from the
  included data.
- The `code/analysis/v10/` directory is an archived revision-10 verification
  and plotting package. Its output uses the revision-10 table numbering (for
  example its "Table 1" is a different table). It is included for provenance and
  for the matched-request/case checks; the final manuscript mapping is the one
  in this document and in the top-level README.

## Raw archives

The temporal, schedule, and direction directories include the original raw
archives in addition to the extracted summaries. These archives contain
per-state and per-attempt records, including absolute paths from the original
AutoDL workspace. They are included to preserve the full experimental record;
the extracted summaries are the files used for the tables.
