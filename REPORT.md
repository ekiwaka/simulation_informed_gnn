# Localising abnormal regions with graph and simulation scores

The graph model and the simulation shared, on average, only one or two of their five highest-ranked regions per subject. Some of those disagreements were useful. Across 28 test subjects, average precision rose from **0.538** for the graph model alone to **0.693** when I included the simulation, against a positive rate of **0.072**. A simple average already reached **0.657**.

## 1. Data and experimental setup

The 140 subjects contributed 9,520 nodes, of which 692 were labelled abnormal (7.27%). I kept the supplied split of 84 training, 28 validation and 28 test subjects. All 68 regions belonging to a subject stayed together.

I aligned features, labels and simulation scores by subject and node ID, checking the region names against the node index. The adjacency files contain no region identifiers, so I assumed the documented row and column order of 0–67. The loader checks each matrix for shape, symmetry, finite non-negative weights and a zero diagonal.

I split the validation set evenly by subject, preserving the proportion with modality B in each half. Fourteen subjects served for tuning and early stopping. The other 14 provided the data for calibration. The pipeline records the selected settings before loading the test graphs.

## 2. Non-graph baseline

I fitted an L2-regularised logistic regression to individual nodes. It had access to the same six A features, seven B features and B availability flag as the joint graph model. This comparison asks how far the measurements at a region can take us on their own.

I evaluated six values of the inverse regularisation strength and three positive-class weights. The best [validation result](results/baseline_grid.csv) used C = 0.1 and a positive weight of 12. I used average precision for selection because abnormal nodes were rare and the task rewards ranking them near the top.

## 3. Graph model and adjacency controls

A shared 32-unit ReLU layer encodes each region. One weighted GraphSAGE step then combines the region’s own representation with the weighted mean of its neighbours. I divided each edge weight by the sum of the weights leaving that node. This keeps the scale of the neighbourhood average comparable across regions, while the separate self term retains the region’s own measurements.

I trained with Adam, 15% dropout and binary cross-entropy that weighted each positive three times as heavily as a negative. Training stopped after 22 epochs without improvement in tuning average precision, up to a maximum of 150 epochs. I repeated training with five matched seeds for each adjacency.

| Adjacency | Prevalence | AUPRC | AUROC | Top-k Dice |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.072 | 0.521 ± 0.011 | 0.908 ± 0.003 | 0.534 ± 0.026 |
| Shuffled | 0.072 | 0.471 ± 0.015 | 0.880 ± 0.005 | 0.472 ± 0.007 |
| Identity | 0.072 | 0.461 ± 0.013 | 0.880 ± 0.004 | 0.459 ± 0.015 |

The three metrics show the mean ± sample standard deviation across runs. The original graph ranked first in all five comparisons. The [node-level analysis](ANALYSIS.md) examines where that advantage came from and how much of it can be attributed to the edge weights.

## 4. What does the second modality add?

Modality A had 3,389 missing entries out of 57,120 (5.93%). I estimated each feature’s mean and standard deviation from observed training values. Filling gaps with the training mean gives a standardised value of zero and keeps the remaining measurements for that node.

For 35 subjects, all seven B features were missing across the entire graph. I set the standardised B block to zero and supplied an availability flag so the joint model could distinguish absence from an observed value near the mean. For B alone, every node of an affected subject received the training prevalence. All nodes then tie, so the model cannot localise an abnormality for that subject.

| Modality B | Subjects | Prevalence | A only AP | B only AP | A + B AP | Final AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Available | 21 | 0.073 | 0.439 | 0.443 | 0.562 | 0.714 |
| Missing | 7 | 0.069 | 0.498 | 0.069 | 0.480 | 0.633 |

The clearest comparison is within the 21 subjects who had both measurements. A and B performed almost equally well in isolation. Together they improved average precision (AP) over A by **0.123** (95% interval 0.063 to 0.193). Each modality therefore appears to supply information the other misses.

For the seven subjects without B, the joint model trailed A alone by 0.019 AP. The availability flag allowed the model to score every region, but this small subgroup gives little precision about the cost of missing B.

## 5. When should the simulation influence the prediction?

**Standalone performance.** The independent simulation achieved test AP of 0.405 against 0.072 prevalence, AUROC of 0.773 and mean Dice of 0.456. I compared its rankings with those of the graph model before combining their scores.

**Agreement.** Across test subjects, the mean within-subject Spearman correlation was 0.251. On average, the graph and simulation shared 1.5 of their five highest-ranked regions (30%). I used a fixed list length here so that agreement could be measured without knowing the true number of abnormal regions.

**Disagreement.** For six subjects, the two lists had no regions in common. Five of the six had simulation confidence below 0.22. The exception, `sub-113`, had confidence 0.875. Of its three abnormal regions, the simulation ranked nodes 61 and 49 first and second, while the graph ranked node 60 second. The two methods had found different parts of the same set. [Subject-level agreement](results/test_agreement.csv) shows why confidence alone cannot identify every disagreement.

**Choosing the rule.** The validation results suggested when to use the simulation. In the eight subjects with confidence at or below 0.5, simulation AP was 0.090 against 0.077 prevalence. In the remaining 20 it reached 0.715 against 0.069 prevalence. Equal weighting risked giving a weak simulation as much influence as the graph in the first group.

To put the two scores on comparable scales, I fitted a separate logistic calibration model to each source using the logits of clipped probabilities. I then compared equal averaging with a rule that uses the calibrated graph alone up to confidence 0.5. Above that threshold, I tried simulation weights from 0.1 to 0.9. The [tuning results](results/fusion_grid.csv) favoured 60% simulation and 40% graph, although the difference between weights of 0.5 and 0.6 was less than 0.001 AP. Several nearby weights therefore look plausible.

## 6. Test results

The test set contained 137 abnormal nodes among 1,904. AUPRC is non-interpolated average precision. I pooled nodes for AUPRC and AUROC. For Dice, I selected the top k regions within each subject, where k was the true number of abnormal regions, then averaged Dice across subjects. Only this evaluation step used the true k. Lower node IDs broke ties.

| Model | Prevalence | AUPRC | AUROC | Top-k Dice |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.072 | 0.468 | 0.887 | 0.491 |
| GraphSAGE, A + B | 0.072 | 0.538 | 0.913 | 0.547 |
| Shuffled adjacency | 0.072 | 0.477 | 0.886 | 0.480 |
| Identity adjacency | 0.072 | 0.467 | 0.883 | 0.466 |
| GraphSAGE, A only | 0.072 | 0.444 | 0.886 | 0.461 |
| GraphSAGE, B only | 0.072 | 0.362 | 0.806 | 0.355 |
| Simulation alone | 0.072 | 0.405 | 0.773 | 0.456 |
| Equal average | 0.072 | 0.657 | 0.937 | 0.586 |
| **Confidence-based fusion** | 0.072 | **0.693** | **0.944** | **0.659** |

For models trained with five seeds, this table scores the average predicted probability at each node. Section 3 instead reports the average of the five individual runs. For GraphSAGE, these two summaries give 0.538 and 0.521 AP, respectively.

On the 14 tuning subjects, confidence-based fusion reached 0.657 AP, ahead of equal averaging at 0.585 and GraphSAGE at 0.494 (prevalence 0.070). That choice determined the submitted [predictions](predictions.csv).

On test, fusion improved AP over GraphSAGE by **0.155** (95% interval 0.078 to 0.230). Its advantage over equal averaging was **0.036** (−0.008 to 0.090). The evidence supports combining the two sources. It leaves open whether the confidence rule consistently beats a simple average.

The optional [stacking experiment](BONUS.md#b08-learning-how-much-to-trust-the-simulation) reached 0.717 AP on the same test set (prevalence 0.072). Its advantage over the submitted rule was 0.025, with a 95% interval from −0.026 to 0.064. I kept the original submission because switching on the strength of that result would use the test set for model selection.

## 7. Robustness and limitations

The pipeline checks that each test subject has one finite probability in [0, 1] for every node. All 28 subjects passed, including the seven missing B. I estimated [paired confidence intervals](results/differences.csv) by resampling whole subjects 2,000 times, keeping each graph and all its predictions together.

**Limitations.** The 1,904 test rows represent just 28 independent subjects. The same 14 tuning subjects informed early stopping and the fusion choice. The intervals describe uncertainty for the fitted models on this cohort and do not cover retraining or all comparisons jointly.

**Further work.** I would repeat model selection across subject-level folds within the development data. I would track how often a confidence threshold helps, then assess calibration separately for subjects with and without B on an independent cohort. Those checks would tell me more about the reliability of the submitted probabilities than a finer search over fusion weights.
