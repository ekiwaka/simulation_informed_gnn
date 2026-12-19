# Additional experiments

The [main report](REPORT.md) describes how I chose the model used for [predictions.csv](predictions.csv). These eight experiments examine the predictions and a few choices behind them. The most informative comparison was between two ways of changing the graph. Removing weaker edges hurt localisation, whereas moving the weights around on the existing edges had a smaller, less certain effect.

The experiments use the same 28 test subjects as the main report. I report AUPRC as average precision (AP). The full test set has 137 positives among 1,904 nodes, so the reference AP is 0.072. For models trained with five seeds, I averaged the predicted probabilities before scoring. Differences use the unrounded scores.

For B03–B08, I estimated 95% intervals for paired differences by resampling whole subjects 2,000 times. Each draw kept the same subjects in both models. These intervals describe the fitted predictors and are unadjusted for multiple comparisons. The [README](README.md#4-run-the-bonus-experiments) gives the command for each module.

## B01. Intervention overlap and outcome

Did subjects with a seizure-free outcome have greater overlap between the predicted regions and the intervention mask?

I took the five highest-scoring regions for each subject. Five was close to the training average of 4.99 abnormal regions per subject and could be fixed without consulting individual test labels. I then computed Dice between those five regions and the set marked `resected`. The denominator accounts for differences in the size of the intervention.

| Seizure-free outcome | Subjects | Mean intervention Dice |
| --- | ---: | ---: |
| Yes | 20 | 0.545 |
| No | 8 | 0.605 |

The [mean difference](bonuses/b01/results/association.csv), seizure-free minus the other group, was **−0.060**. The 95% interval from 10,000 bootstrap draws within the two groups was **−0.228 to 0.118**. A two-sided permutation test with 49,999 random reassignments of subjects, preserving both group sizes, gave **p = 0.456**.

![Each point represents one subject. Horizontal lines mark the group means.](bonuses/b01/results/figure.png)

The observed difference went in the opposite direction to the proposed association. Both groups included subjects with substantial overlap, and only eight subjects contributed to the second mean. The interval allows differences in either direction. The permutation test also assumes that the groups are exchangeable under the null. Differences in intervention extent or case mix could complicate that assumption.

This was the only experiment that read `resected` and `engel_1_seizure_free`. I checked the predictions against the submitted CSV before calculating overlap.

## B02. Uncertainty at individual regions

I measured how much the five fitted models disagreed at each node. For each of the [1,904 predictions](bonuses/b02/results/uncertainty.csv), I took the sample standard deviation of the five probabilities after calibration and fusion. I sorted nodes by that standard deviation and divided them into five nearly equal groups.

| Ensemble spread | Nodes | Mean standard deviation | Mean squared error |
| --- | ---: | ---: | ---: |
| Lowest fifth | 381 | 0.0011 | 0.0009 |
| Second | 381 | 0.0031 | 0.0113 |
| Third | 380 | 0.0060 | 0.0239 |
| Fourth | 381 | 0.0124 | 0.0446 |
| Highest fifth | 381 | 0.0361 | 0.1176 |

[Mean squared error](bonuses/b02/results/figure.png) increased at every step. That relationship was weaker when I averaged within each subject first. Across the 28 subjects, the [Spearman correlation](bonuses/b02/results/subject_correlations.csv) between mean spread and mean squared error was just 0.188. A group of uncertain nodes can be worth examining even when the subject’s average spread looks unremarkable.

One property of the fusion rule matters here. At high simulation confidence, every member uses the same simulation score with a weight of 0.6. This reduces the standard deviation across members to 40% of the spread of their calibrated graph scores. All five can therefore agree closely and still inherit the same simulation error. I would use spread to flag regions for review. It cannot provide a calibrated probability interval.

## B03. Propagation depth

How far should information travel before classifying a region? I held the encoder, direct connection to the readout and parameter count fixed. With row-normalised adjacency P and node embeddings H, the message reaching the readout was PH, P²H or P³H. I retrained each variant with the same five seeds and stopping rule.

| Steps | Prevalence | AP | AUROC | Dice | Variance retained |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.072 | 0.538 | 0.913 | 0.547 | 6.66% |
| 2 | 0.072 | 0.495 | 0.893 | 0.488 | 1.23% |
| 3 | 0.072 | 0.485 | 0.888 | 0.488 | 0.42% |

Relative to one step, the [AP differences](bonuses/b03/results/differences.csv) were **−0.042** for two steps (95% interval −0.073 to −0.017) and **−0.053** for three (−0.085 to −0.024).

The [variance calculation](bonuses/b03/results/dispersion.csv) helps explain the decline. For each fitted model, I measured variance across regions within each subject, averaged over subjects and features, then divided the result after propagation by the result before propagation. The table averages these ratios over seeds. By the third step, the messages reaching different regions were very similar. This is consistent with oversmoothing, although the encoder also changed during retraining and the direct path still carried each region’s own features.

## B04. Keeping the edges and shuffling the weights

The [main adjacency control](ANALYSIS.md) moves entire neighbourhoods between regions. Here I kept every pair of connected regions in place. Within each subject, I permuted the positive weights in the upper triangle, reflected them across the diagonal and normalised the rows again. This preserves the number of neighbours at each node and the graph’s distribution of weights. The total weight incident on an individual node can change.

| Weight assignment | Prevalence | AP | AUROC | Dice |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.072 | 0.538 | 0.913 | 0.547 |
| Permuted | 0.072 | 0.520 | 0.908 | 0.556 |

The [original assignment gained 0.017 AP](bonuses/b04/results/differences.csv), with a 95% interval from −0.002 to 0.034. Dice slightly favoured the permutation. For comparison, changing the alignment of entire neighbourhoods cost 0.061 AP (0.029 to 0.098). The stronger evidence concerns which regions share an edge. The contribution of the exact weight on that edge remains uncertain.

## B05. Removing weak edges

I next asked whether the strongest connections carried enough information on their own. I computed thresholds separately for each subject using the median and upper quartile of positive undirected weights. I retained ties at the threshold, normalised the remaining rows and retrained the model. A region left without neighbours used its own embedding in the message channel.

| Edges retained | Test edges | Isolated nodes | Prevalence | AP | Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 17,250 | 0 | 0.072 | 0.538 | 0.547 |
| At or above the median | 8,633 | 2 | 0.072 | 0.515 | 0.531 |
| At or above the upper quartile | 4,323 | 56 | 0.072 | 0.485 | 0.526 |

The [median threshold](bonuses/b05/results/differences.csv) cost 0.022 AP. The interval for the change was −0.0482 to −0.0003, close enough to zero to warrant caution across several comparisons. Keeping only the strongest quarter cost 0.053 AP (change −0.089 to −0.019) and left [56 nodes isolated](bonuses/b05/results/graphs.csv).

Taken together, B04 and B05 suggest that even a weak edge can be useful because it gives access to another region’s features. Thresholding also changes connectivity and rescales the surviving edges, so this experiment cannot identify which deleted connections mattered. The implementation still multiplies dense 68 × 68 matrices, so removing edges brings no corresponding reduction in the number of matrix operations.

## B06. A second non-graph baseline

I fitted a histogram gradient boosting classifier to the same node features and B availability flag as logistic regression. This gave a nonlinear model access to feature interactions without using any edges. I disabled internal early stopping to keep model selection on the supplied validation subjects.

The [12 validation settings](bonuses/b06/results/grid.csv) combined three leaf limits, two iteration counts and two positive-class weights. The best setting used at most 31 leaves, 50 iterations and unit class weights. Its tuning AP was 0.381 against prevalence 0.070.

| Model | Test prevalence | AP | AUROC | Dice |
| --- | ---: | ---: | ---: | ---: |
| Histogram gradient boosting | 0.072 | 0.399 | 0.867 | 0.473 |
| Logistic regression | 0.072 | 0.468 | 0.887 | 0.491 |
| GraphSAGE | 0.072 | 0.538 | 0.913 | 0.547 |

Boosting [trailed logistic regression](bonuses/b06/results/differences.csv) by 0.069 AP (boosting minus logistic regression, −0.124 to −0.008). The simpler baseline was the more demanding comparison here. The identity-adjacency experiment still gives the cleaner test of message passing because it also holds the neural architecture fixed.

## B07. Training with an occasionally hidden modality

The core model fills missing B values with zero after standardisation and supplies an availability flag. I tested whether the model would rely less on B if it sometimes had to predict without an observed block during training.

At each epoch, I independently selected subjects with probability 0.25 and set the entire B block and its flag to zero for all 68 nodes. A separate random generator preserved the matched initialisations and activation dropout. Both approaches received the same inputs at inference.

| Test group | Subjects | Prevalence | Core AP | Masking AP | Change in AP (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 28 | 0.0720 | 0.5376 | 0.5379 | +0.0003 [−0.0104, 0.0111] |
| B available | 21 | 0.0728 | 0.5625 | 0.5623 | −0.0002 [−0.0128, 0.0107] |
| B missing | 7 | 0.0693 | 0.4797 | 0.4776 | −0.0022 [−0.0217, 0.0168] |

The [seven subjects without B](bonuses/b07/results/absent_intervals.csv) are the group this change was intended to help. Their mean Dice was 0.4405 under both strategies. The [subjects with B](bonuses/b07/results/present_intervals.csv) also showed little change. I would keep the simpler approach for this dataset. Seven subjects provide too little evidence to assume that the two strategies would perform equally well under a different pattern of missingness.

## B08. Learning how much to trust the simulation

The submitted rule changes abruptly at a simulation confidence of 0.5. I fitted a logistic regression that lets the influence of the simulation vary continuously instead. I used the 14 validation subjects reserved for calibration and fixed the inverse regularisation strength at C = 0.1.

The inputs were the logits of the mean graph score and simulation score, confidence centred at 0.5, and the product of centred confidence and the simulation logit. The [fitted coefficients](bonuses/b08/results/coefficients.csv) make the effect easy to inspect. At confidence 0.5, the coefficient on the simulation logit is 0.246. At confidence 0.9 it rises to 0.658. At confidence 0.2 it becomes slightly negative (−0.064). I would want to check whether that reversal persists in a larger calibration set.

| Predictor | Prevalence | AP | AUROC | Dice |
| --- | ---: | ---: | ---: | ---: |
| GraphSAGE | 0.072 | 0.538 | 0.913 | 0.547 |
| Simulation | 0.072 | 0.405 | 0.773 | 0.456 |
| Equal average | 0.072 | 0.657 | 0.937 | 0.586 |
| Submitted confidence rule | 0.072 | 0.693 | 0.944 | 0.659 |
| Learned combination | 0.072 | 0.717 | 0.940 | 0.679 |

The learned combination [gained 0.061 AP over equal averaging](bonuses/b08/results/differences.csv) (95% interval 0.010 to 0.108). Against the submitted rule the gain was **0.025**, with an interval from **−0.026 to 0.064**. AUROC was slightly lower.

![Paired AP differences between the learned combination and the four alternatives. The comparison with the submitted rule crosses zero.](bonuses/b08/results/figure.png)

The learned combination is the experiment I would repeat first. I would fit it on several subject-level calibration splits and check how often the low-confidence coefficient changes sign. The original confidence rule remains in the submission because it was selected on validation data. Choosing the higher test AP here would turn the test subjects into a second tuning set.
