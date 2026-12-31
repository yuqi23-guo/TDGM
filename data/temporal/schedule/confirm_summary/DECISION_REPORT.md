# Frozen temporal-window confirmation: decision report

## Confirmatory protocol

- 50 new protein target directories excluded from all 20 development targets.
- Target selection used evenly spaced directory-name quantiles before any model outcome was observed.
- Three fixed seeds and one attempt per seed: 150 paired states per arm.
- Frozen arms: prior only, numerical shadow, uniform scale 0.01, uniform scale 0.003, and the selected 50%-80% scale-0.01 window.
- The 50%-80% window and uniform-0.003 comparator have the same nominal budget of 0.3.
- All 750 trajectories completed without program failure.
- This set is independent of schedule selection, but cannot be called training-out-of-distribution because the available official split file is corrupted.

## Reproducibility control

Prior shadow and prior only had exactly the same clash-atom fraction, connectivity, reconstruction status, QED, and SA. Their clash-energy difference was 5.1e-9 with a pocket-cluster 95% CI spanning zero.

The fixed-output replay deviation was 2.67e-5 Angstrom on the first confirmation pocket, with exact RNG and atom features. A retained failed audit records that this exceeded the original arbitrary 1e-5 threshold; the rerun used a documented 1e-4 threshold and required endpoint labels to match.

## Frozen primary comparison: 50%-80% versus uniform 0.003

- Final clash energy: delta -5.0e-5, 95% CI [-8.1e-5, -2.6e-5].
- Final clash-atom fraction: delta +0.0020, 95% CI [-0.0040, +0.0080].
- Connected rate: delta 0.0000, 95% CI [-0.0400, +0.0400].
- Reconstruction rate: delta +0.0067, 95% CI [-0.0333, +0.0467].
- Conditional QED: delta +0.0037, 95% CI [-0.0126, +0.0221].
- Realized correction path: delta -0.0274, 95% CI [-0.0435, -0.0120].
- Internal pair-distance displacement relative to prior: delta -0.0508 Angstrom, 95% CI [-0.0730, -0.0317].
- Diversity: delta +0.0055, 95% CI [-0.0002, +0.0114].

The temporal window reproducibly reaches lower residual clash energy with slightly less realized correction and substantially less coordinate displacement. It does not reduce the number of clashing atoms relative to the matched-budget uniform schedule.

## Comparison with no guidance

The selected window reduced final clash-atom fraction by 0.0297 and clash energy by 2.14e-4 versus prior only. Its connected-rate point estimate was 0.0267 lower than prior, with a wide 95% CI [-0.0867, +0.0333]. Therefore an absence of connectivity harm is not established.

## Critical baseline failure

Uniform scale 0.01 achieved:

- clash-atom fraction 0.1020, versus 0.1960 for the selected window;
- connected rate 0.6000, versus 0.5200 for the selected window;
- reconstruction rate 0.6200, versus 0.5467 for the selected window.

Uniform scale 0.01 used a much larger realized correction path (1.3545 versus 0.4225) and produced much larger internal pair-distance displacement (0.2713 versus 0.0699 Angstrom). However the present experiment does not show that this displacement is chemically harmful. It cannot be used to dismiss the stronger uniform baseline.

## Decision

1. The temporal-mechanism claim is supported: later-window corrections are more efficient and are less overwritten.
2. The current 50%-80% schedule is not a performance-superior model.
3. The result supports an efficiency or budget-constrained claim, not an absolute-quality claim.
4. Do not revise the main paper to present the current window as the best method.
5. Stop before adding a state-trigger or trust-ratio module. That is a model redesign requiring explicit authorization.
6. A defensible redesign should compare stronger windowed schedules at matched realized correction path and/or an adaptive controller that continues correction only while clashes remain, with raw chemical-geometry validity as a primary guardrail.
