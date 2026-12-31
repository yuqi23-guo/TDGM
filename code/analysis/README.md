# Analysis and verification

## `verify_release.py`

Run from the repository root:

```bash
python code/analysis/verify_release.py
```

It checks Tables 2 and S1-S5 against the included data and checks the structural
counts. Table 1 is checked for shape only; see
[../../docs/PROVENANCE.md](../../docs/PROVENANCE.md).

Dependencies: Python 3.10+, NumPy, pandas.

## `v10/`

This is the archived revision-10 verification and plotting package. It has its
own `data/`, `case_data/`, and output directories so that the scripts run from
that folder. Its table numbering is specific to revision 10; it is not the
final manuscript numbering.

Useful scripts:

- `verify.py`: checks the 24-group summaries and paired statistics.
- `matched.py`: reconciles the 1,728 request records with the archived
  matched-request structures and transition counts.
- `verify_cases.py`: checks the case structure hashes and archived metrics.
- `check_design.py --replay`: replays the archived contrasts, sign-flip
  adjustments, and the fine-tuning intervals.
- `plot_modules.py`, `plot_cases.py`, `plot_all_cases.py`,
  `plot_matched.py`, `plot_temporal.py`: the archived figure scripts.

From `code/analysis/v10`:

```bash
python verify.py
python matched.py
python verify_cases.py
python check_design.py --replay
```

The scripts use the data copies inside `v10/`. The final manuscript table
mapping is documented in `../../docs/PROVENANCE.md`.
