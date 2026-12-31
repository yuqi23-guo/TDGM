# Same-state temporal intervention decision report

## Protocol status

- Development causal diagnosis; not held-out performance confirmation.
- 20 pockets, 3 seeds, 2 independent attempts: 120 primary states.
- Five saved generation-progress stages: 10%, 30%, 50%, 70%, and 90%.
- From each saved state: uninterrupted base, restored shadow, four-step raw correction, and four-step fixed-per-active-step-norm correction.
- All 120 primary blocks completed; no failed blocks.
- Pocket is the clustering unit for bootstrap confidence intervals.

## Numerical validity

The fixed-network-output smoke test reproduced the unmodified sampler with a maximum coordinate difference of 1.19e-6 A, zero atom-feature difference, and identical RNG state.

Restored shadow branches had median final coordinate deviations from the uninterrupted base of 2.5e-06 A at 10% and 1.19e-07 A at 90%. The largest observed shadow deviation was 0.000272 A. Reported clash effects are substantially larger than this numerical coordinate floor.

## Main result: time dependence is supported at the mechanism level

Raw four-step intervention retained 0.50 of its end-of-intervention clash-energy effect after ten further updates at 10% progress, versus 0.93 at 70% progress.

The paired 70%-minus-10% contrast in the ten-step clash-energy effect was -2.81e-05, with a pocket-cluster 95% CI [-4.69e-05, -1.2e-05]. Negative values mean that the later intervention retained more clash reduction.

For the unequal final horizons, aggregate final/end-of-intervention retention rose from 0.23 at 10% to 0.99 at 90%. This is descriptive because the 10% branch has many more subsequent updates than the 90% branch. The fixed ten-update comparison is the cleaner evidence.

Final clash-atom-fraction effects versus shadow were:
- 10%: -0.0025, 95% CI [-0.0058, 0.0004]
- 70%: -0.0046, 95% CI [-0.0075, -0.0021]
- 90%: -0.0075, 95% CI [-0.0112, -0.0038]

Thus early corrections are more frequently overwritten, while later corrections remain visible in the final coordinates.

## Limits and trade-off

This experiment does not show that progressively increasing guidance is optimal. Baseline clash energy itself increased from 10% to later stages, and intervention eligibility decreased from 0.842 at 10% to 0.667 at 90%.

The raw correction increased internal pair-distance RMSD at 90% by 0.0073 A versus shadow, 95% CI [0.0046, 0.0102]. The magnitude is small, but it shows that the strong retained late effect also leaves a larger structural imprint.

Connectivity and QED changes were small and inconsistent across stages. Therefore this run establishes a temporal mechanism but does not establish an overall molecular-quality improvement.

## Decision

1. Retain the temporal-misalignment problem statement, phrased narrowly: the persistence of a physical correction depends on generation stage, and early corrections are more strongly attenuated by later denoising.
2. Do not claim that a monotonic weak-to-strong schedule is already validated.
3. Do not revive the directional-projection module. The earlier direction diagnostic did not link negative cosine to molecular harm.
4. The next model comparison should test a constant-strength middle/late window against uniform matched-budget guidance, with a state trigger as a separate ablation.
5. Use the 50%-80% interval as the first candidate window. It preserves most of the short-horizon effect while avoiding making the 90% high-retention/high-imprint point the sole design target.
