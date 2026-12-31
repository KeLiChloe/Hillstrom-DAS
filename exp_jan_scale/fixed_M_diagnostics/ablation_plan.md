# Decision-aware splitting and model selection

## What the two diagnostics establish

The single-leaf reference estimates its action on the same pilot as each fitted policy. It never uses implementation outcomes to choose an action. For each outcome model and seed, evaluate both policies on the same implementation observations with the same AIPW scores. Report the paired difference in basis points of conversion. One basis point equals 0.01 percentage points.

The primary analysis covers all runs. The subset selected with M greater than one is descriptive because the same pilot data determine both inclusion and the fitted policy. The 8 outcome models reuse the same underlying split within a seed. Monte Carlo intervals group the 8 models by seed and describe variability under resampling this fixed dataset. They do not measure uncertainty across populations.

## Primary ablation — change one criterion in a common tree

Use the same inputs, feature and threshold candidates, minimum arm counts, best-first growth, tie rule, stopping rule, action estimator and evaluation observations in both trees. Change only the gain used to choose the next split.

- **Predictive gain.** For a node, fit a constant outcome probability separately for each observed treatment arm. Use the reduction in summed binary log loss from parent to children. Define the log loss at pure nodes by continuity.
- **Decision-aware gain.** Use the current DAS policy-value gain with the same pilot and outcome model.
- **Leaf actions.** Use DiM in both trees. Keep the action estimator fixed inside candidate evaluation as well as after fitting.
- **Tree budget.** Report all target sizes from 1 to 8, including attained leaf counts. Use identical admissibility rules. M = 1 should produce identical actions and AIPW under both criteria. Verify that every tree replay at its chosen M reproduces the saved policy.
- **Primary contrast.** For each fixed M, subtract the predictive tree's implementation AIPW from the decision-aware tree's AIPW, paired within the same seed and outcome model. Plot the whole curve. Treat M = 2 as an exploratory diagnostic of the first split in these already inspected data.

### Model-selection comparison

Generate each candidate path once per training fold and evaluate it on the corresponding held-out pilot fold. Compare the following four policies on an untouched implementation set.

| Split criterion | Select M by validation log loss | Select M by validation policy value |
|---|---|---|
| Predictive | A | B |
| Decision-aware | C | D |

Use the same folds, candidates, and smaller-M rule for exact ties. For validation log loss, specify smoothing before fitting to handle pure leaves. For policy-value selection, reuse the existing DAMS fold protocol. Include M = 1 in both selectors.

- **Splitting with a given selector** compares C with A and D with B. Each selector can choose different M for different trees.
- **Selection within a tree** compares B with A and D with C.
- **Interaction** equals (D minus C) minus (B minus A). A positive interaction means policy-value selection helped the decision-aware tree more.
- **Practical impact** compares each selected policy with the common single-leaf reference. A relative advantage over another tree can coexist with a loss versus the reference.

## Secondary comparison — common segment budget

Compare DAS, MST, K-Means, GMM and CLR with DiM at each target M. This measures the performance of complete segmentation methods at a common nominal budget. MST uses the MST-DAMS candidate path before selection, with depth ceil(log2 M) followed by pruning. It does not use the separately tuned fixed-depth MST benchmark. Record attained Pilot segment counts for every model. Use an actual single segment at M = 1.

Before pooling results across outcome models for a final paper comparison, harmonize any baseline fitting configurations that differed across runs, or report stratified sensitivity results. A model trained with a different initialization procedure may give a different policy even with the same seed.

## Follow-up mechanism checks

Compare the pilot gain at the root with the implementation AIPW change of the two-leaf policy. Report proportions that change actions, the number of positive outcomes per arm, and the fraction of policies that recommend the same action everywhere. If the pilot gains systematically disappear on implementation, test honest split selection and action estimation on separate pilot subsets. Preserve the implementation set for evaluation.

Treat zero treatment cost as a separate scenario. A subsequent cost analysis should apply an identical prespecified grid to both criteria and use net policy value throughout. Keep negative outcomes visible. Confirm any revised method on independent data or a simulation with known treatment-effect heterogeneity.
