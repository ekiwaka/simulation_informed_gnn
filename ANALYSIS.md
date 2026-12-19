# How much of the improvement comes from the graph?

I interpret a 1% improvement here as one absolute percentage point of AUPRC, or 0.010 in average precision (AP). If I saw that difference in a single run against logistic regression, I would withhold judgement. Moving from logistic regression to GraphSAGE changes two things at once. It introduces a nonlinear encoder and gives each node access to its neighbours. Either could improve the ranking.

The most informative result in these experiments is how close the identity model came to logistic regression. On the same test subjects, their AP scores were **0.467 and 0.468**, respectively, against a prevalence of **0.072**. Restoring the original neighbourhoods raised AP to **0.538**. I use the graph model before simulation fusion throughout this analysis so the simulation cannot account for the difference.

## What the controls remove

I trained a network for each combination of adjacency and seed, keeping the input features, hidden width, optimiser, training budget and early-stopping rule fixed. Each run selected its own checkpoint on the same validation subjects.

- **Identity adjacency** feeds each node its own representation through the neighbourhood channel. The encoder and readout remain in place, but no information crosses an edge. This tests how much the nonlinear node model can achieve on its own.
- **Shuffled adjacency** applies the same permutation to the rows and columns of each subject’s matrix while leaving the features and labels in their original order. No node keeps its original index. The weighted graph and its degree distribution survive the permutation, but the neighbourhoods are assigned to different regions. This tests whether aggregating from the correct neighbours matters.
- **Original adjacency** uses each subject’s supplied connections and weights. Its advantage over both controls is the evidence for useful neighbourhood information.

The shuffle preserves the distribution of degrees across a graph. An individual region can acquire a different degree and total edge weight. The comparison therefore tests the alignment of the graph as a whole with the node data. It cannot isolate a particular edge or mechanism.

## Could a different seed explain the result?

The table gives test AP for each [matched run](results/seeds.csv). The last column subtracts the shuffled score from the original score within the same seed.

| Seed | Prevalence | Original | Shuffled | Identity | Original − shuffled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.0720 | 0.5329 | 0.4831 | 0.4790 | +0.0498 |
| 29 | 0.0720 | 0.5202 | 0.4636 | 0.4539 | +0.0566 |
| 47 | 0.0720 | 0.5208 | 0.4802 | 0.4601 | +0.0406 |
| 71 | 0.0720 | 0.5267 | 0.4788 | 0.4661 | +0.0480 |
| 101 | 0.0720 | 0.5040 | 0.4486 | 0.4444 | +0.0554 |
| **Mean** | 0.0720 | **0.5209** | **0.4709** | **0.4607** | **+0.0501** |
| Sample SD | — | 0.0108 | 0.0145 | 0.0130 | 0.0064 |

A one-point gain is about as large as the standard deviation of an individual graph run. That makes a single run hard to interpret. Here, even the smallest matched gain over shuffled adjacency was 0.0406. The original graph also beat identity in every run. For the shuffled model, the seed changes both the training randomness and the permutation.

## Would the result survive a different mix of subjects?

Five seeds still give us the same 28 test subjects. To estimate sensitivity to the mix of subjects, I averaged the five probabilities for each node, then drew 2,000 bootstrap samples of 28 subjects with replacement. Each draw kept all 68 nodes together and used the same subjects for every predictor. I recomputed pooled AP and AUROC and mean subject-level Dice before taking the paired differences.

| Original graph compared with | ΔAUPRC (95% CI) | ΔAUROC (95% CI) | ΔDice (95% CI) |
| --- | ---: | ---: | ---: |
| Logistic regression | +0.070 [0.038, 0.106] | +0.026 [0.014, 0.039] | +0.056 [0.003, 0.110] |
| Identity | +0.071 [0.036, 0.116] | +0.029 [0.016, 0.045] | +0.081 [0.026, 0.133] |
| Shuffled | +0.061 [0.029, 0.098] | +0.027 [0.014, 0.042] | +0.068 [0.012, 0.125] |

The [intervals](results/differences.csv) use the 2.5th and 97.5th percentiles of the paired differences. They describe the fitted ensembles. Repeating the entire training and selection procedure on a new sample would introduce further uncertainty.

## Which regions did the graph recover?

For each subject, I examined the highest-ranked k nodes, with k set to the number of labelled abnormal regions for evaluation. A recovery is a labelled positive that entered this set under GraphSAGE. A loss is one that left it.

Logistic regression found 70 of the 137 positives across these lists. GraphSAGE found 77. **Eleven regions entered and four left.** Eight subjects gained at least one correct prediction overall, two lost one and 18 had the same count. The table lists every change among the labelled positives. Ranks run from 1 to 68, with 1 the highest score.

| Subject | k | Region (node ID) | Logistic rank | Graph rank | Change |
| --- | ---: | --- | ---: | ---: | --- |
| sub-009 | 4 | L_supramarginal (29) | 6 | 3 | Recovered |
| sub-016 | 3 | L_isthmuscingulate (8) | 3 | 4 | Lost |
| sub-020 | 6 | L_posteriorcingulate (21) | 10 | 3 | Recovered |
| sub-020 | 6 | R_parahippocampal (48) | 5 | 8 | Lost |
| sub-055 | 5 | R_bankssts (34) | 30 | 5 | Recovered |
| sub-061 | 4 | R_paracentral (49) | 7 | 1 | Recovered |
| sub-066 | 3 | L_posteriorcingulate (21) | 4 | 3 | Recovered |
| sub-079 | 7 | L_inferiortemporal (7) | 7 | 8 | Lost |
| sub-083 | 7 | R_entorhinal (38) | 13 | 5 | Recovered |
| sub-084 | 4 | L_parsorbitalis (17) | 6 | 4 | Recovered |
| sub-094 | 7 | L_inferiortemporal (7) | 10 | 7 | Recovered |
| sub-094 | 7 | R_postcentral (54) | 7 | 10 | Lost |
| sub-119 | 3 | L_precuneus (23) | 8 | 3 | Recovered |
| sub-133 | 7 | L_caudalmiddlefrontal (2) | 9 | 7 | Recovered |
| sub-133 | 7 | L_parsopercularis (16) | 10 | 2 | Recovered |

**The largest recovery was in sub-055.** Node 34 moved from rank 30 to 5. The identity model ranked it 31st and the shuffled model 35th. Only five regions were connected to this node, but 41.2% of its incident edge weight went to other abnormal regions. Of the three adjacency settings, only the original graph brought this node into the top five.

**A subject’s Dice score can hide a swap.** In sub-020, node 21 entered the top six and node 48 dropped out. Dice stayed the same. In sub-094, node 7 entered the top seven, yet that same region fell out of the top seven in sub-079. The changes depend on the subject as well as the region.

Across all 11 recoveries, the mean share of edge weight going to other positive nodes was 19.2%, compared with 13.9% for the four losses. Removing the large recovery in sub-055 lowers the first figure to 17.0%. With only four losses, I would treat this pattern as a hypothesis for another cohort. I used neighbour labels only for this retrospective comparison. The counts describe changes around the Dice cutoff, whereas pooled AP also depends on scores elsewhere in the ranking.

The [node-level results](results/node_changes.csv) contain both the logistic and graph ranks. To reproduce the control ranks, use `results/scores.npz` after a full run. Average each model’s predictions over seeds, then rank the 68 nodes within each subject.

## Do the exact weights matter?

The [weight permutation experiment](BONUS.md#b04-keeping-the-edges-and-shuffling-the-weights) kept every connection in place and reassigned the positive weights among existing edges within each subject. AP fell from 0.538 to 0.520 against 0.072 prevalence. The paired difference was +0.017 with a 95% interval from −0.002 to 0.034. Dice was slightly higher after permutation.

This experiment comes closest to the small improvement in the question. A gain of nearly two AP points still leaves room for no benefit from the original weight assignment. The evidence is stronger for **which regions are connected** than for **how the supplied weights are distributed across those connections**.

## What would change my conclusion?

I would first ask whether the original graph reliably beats both controls. If identity matched it, the node features and encoder could account for the result. If shuffled adjacency matched it, I would question whether the particular neighbourhoods mattered.

Taking 0.010 AP as the smallest gain of interest for this question, an upper confidence bound below 0.010 against both controls would persuade me that any benefit was too small to meet that target. A wide interval covering both zero and a useful gain would leave the question unresolved.

Here the lower bounds against shuffled and identity adjacency were 0.029 and 0.036. Both exceed the one-point target, and every matched run favoured the supplied graph. I conclude that the neighbourhoods helped localise abnormal regions on this split. I would reserve judgement on the precise edge weights and on how well the gain transfers to another cohort.
