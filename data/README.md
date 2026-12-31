# Data overview

This directory contains the inputs, retained structures, and frozen outputs
used for the manuscript tables and figures. File-level details are in
[../docs/DATA_DICTIONARY.md](../docs/DATA_DICTIONARY.md).

| Directory | Contents |
|---|---|
| `pockets/` | 100 CrossDocked2020-derived pocket PDB/SDF inputs, the 24 aligned receptors, and the 100-pocket and 24-group manifests. |
| `structures/` | 985 retained PMDM structures and 964 retained TDGM structures used for Table S4. |
| `ablation_24groups/` | Frozen 24-group matched experiment: manifests, 3,024 attempt records, group metrics, summaries, matched per-request records, and telemetry. |
| `geometry_100pocket/` | Per-molecule properties, Vina modes, geometry/clash/MMFF metrics for the four 1,000-molecule model sets, plus the 985/964 identifier lists. |
| `temporal/` | Same-state persistence and matched-budget scheduling summaries and raw archives. |
| `direction/` | Direction-filtering arm metrics and raw archive. |
| `cases/` | Six matched-request structure sets, four docking cases, and TDGM/PMDM c0096 trajectories. |

Key counts:

- 100 pockets in `pockets/pmdm_valid100/`.
- 24 held-out groups in `ablation_24groups/manifests/`.
- 1,728 matched per-request records (4 conditions x 432).
- 3,024 common-protocol attempt records (7 methods x 432).
- 985 PMDM + 964 TDGM retained structures.

Some archived raw summaries retain absolute paths from the original AutoDL
workspace. They are provenance only. The derived data are from CrossDocked2020;
see [../NOTICE.md](../NOTICE.md) for attribution and terms.
