# Results tables

The files in this directory are machine-readable versions of the manuscript
tables, with numeric values in the manuscript's reported precision. See
[../docs/PROVENANCE.md](../docs/PROVENANCE.md) for how each table was produced.

| File | Manuscript item | Notes |
|---|---|---|
| `table1_main.csv` | Table 1 | 7-method aggregate comparison. Reported values; see `table1_sources.csv` and provenance notes. |
| `table1_sources.csv` | Table 1 attribution | Provenance/source notes for each method row. |
| `table2_ablation.csv` | Table 2 | Matched 2 x 2 timing-by-projection ablation. Verified. |
| `table2_ablation_verified.csv` | Table 2 | Same table recomputed from the common-protocol summary. |
| `supp_table_s1.csv` | Supplementary Table S1 | Efficiency ratios with 95% CIs. |
| `supp_table_s2.csv` | Supplementary Table S2 | Wall-clock timing. The paired difference is in `supp_table_s2_note.txt`. |
| `supp_table_s3.csv` | Supplementary Table S3 | Window-strength confirmation. |
| `supp_table_s4.csv` | Supplementary Table S4 | 100-pocket geometry and strain, from the 985/964 retained sets. |
| `supp_table_s5.csv` | Supplementary Table S5 | Four representative docking cases. |
| `docking_cases.csv` | Supplementary Table S5 | Same cases with the data folder names. |
| `figure2_data.csv` | Figure 2 | Long-form means and 95% CIs for the four conditions. |
| `figure3_matched_requests.csv` | Figure 3 | Copy of the 1,728 matched per-request records. |

Rounding: values are rounded to the precision shown in the manuscript. The
`verify_release.py` script recomputes the tables from the included data with
appropriate tolerances. The confidence intervals in Tables S3 and S4 are the
archived manuscript intervals; point estimates are recomputed.
