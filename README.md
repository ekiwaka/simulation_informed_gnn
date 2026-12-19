# Simulation-informed node localisation

Each subject has a graph of 68 brain regions. The task is to assign a probability of abnormality to each region. I started with a node-wise logistic regression, then tested whether a region’s neighbours, a second set of measurements and an independent simulation each improved the ranking.

On the 28 test subjects, average precision rose from **0.468** with logistic regression to **0.538** with the graph model and **0.693** after incorporating the simulation. The positive rate was **0.072**. The [report](REPORT.md) covers the full comparison. The [graph analysis](ANALYSIS.md) follows the individual regions that changed rank. The [bonus experiments](BONUS.md) examine eight further questions, including how much the edge weights matter and whether a learned fusion rule improves on the submitted model.

## Running the project

The project runs on CPU from a terminal. The original run used Python 3.11 on macOS.

### 1. Set up the environment

```bash
git clone https://github.com/ekiwaka/simulation_informed_gnn.git
cd simulation_informed_gnn
```

Run all commands from the base folder.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
source .venv/bin/activate
```

### 2. Add the data

Place the supplied `data/` folder in the project root, alongside `src/`. The file `data/subjects.csv` and the directory `data/adjacency/` should both be visible from there. The raw data is excluded from Git.

### 3. Run the core experiments

```bash
python -m src.cli
python -m src.cli --mode check
```

The first command uses [configs/default.json](configs/default.json). It fits the baseline, trains all graph variants, selects the fusion rule on validation data and records the choice before evaluating the test subjects. A full run replaces `predictions.csv` and regenerates the tables and figures.

The second command checks the column names, subject and node IDs, row order and probability range. A successful check prints `Verified all 1,904 test predictions`. You can run this check on the supplied CSV before training.

### 4. Run the bonus experiments

Complete the core run in step 3 before starting the bonuses. Each bonus reads the saved core run and writes to its own results directory under `bonuses/`. The submitted predictions stay unchanged.

To run one experiment, use its module name. This command compares one, two and three propagation steps.

```bash
python -m bonuses.b03 --data-dir data
```

To run all eight in Bash or zsh, use the following block. The loop stops if a module fails.

```bash
(
  set -e
  for id in 01 02 03 04 05 06 07 08; do
    python -m "bonuses.b${id}" --data-dir data
  done
  python -m src.cli --mode check
)
```

| Module | Question | Results |
| --- | --- | --- |
| `b01` | Does overlap with the intervention mask differ by outcome? | [Effect size and permutation test](bonuses/b01/results/association.csv) |
| `b02` | Are predictions less reliable where the five models disagree? | [Error by ensemble spread](bonuses/b02/results/bin.csv) |
| `b03` | How far should information travel across the graph? | [Propagation depth](bonuses/b03/results/consolidated_results.csv) |
| `b04` | How much do the individual edge weights matter? | [Weight permutation](bonuses/b04/results/differences.csv) |
| `b05` | What happens when weak edges are removed? | [Edge thresholds](bonuses/b05/results/consolidated_results.csv) |
| `b06` | Does gradient boosting improve on logistic regression? | [Non-graph baselines](bonuses/b06/results/consolidated_results.csv) |
| `b07` | Does hiding B during training help when B is missing at test time? | [Subjects without B](bonuses/b07/results/absent_intervals.csv) |
| `b08` | Can a learned combination improve on the fixed fusion rule? | [Stacked model](bonuses/b08/results/differences.csv) |

If a bonus cannot find `models.joblib` or `scores.npz`, run `python -m src.cli` with the default configuration. Git excludes the fitted models, score arrays and checksums. The bonus modules check these files against the run manifest. If you have changed the data or configuration, regenerate the core outputs before rerunning a bonus.

## Tests and development

| Command | Purpose |
| --- | --- |
| `python -m unittest discover -v` | Run the 15 core and bonus tests with the data in place. |
| `python -m src.cli --mode smoke` | Check the training pipeline with one seed and up to three epochs. Writes to `.smoke/`. |
| `python -m src.cli --mode develop` | Train and select models using only the training and validation subjects. Writes to `.develop/`. |

Use `develop` when changing model settings. Both development modes leave the submitted predictions and full-run results intact.

## Reading the outputs

- [predictions.csv](predictions.csv) contains one row per test subject and node, with columns `subject_id`, `node_id` and `prob_abnormal`.
- [consolidated_results.csv](results/consolidated_results.csv) gives the overall scores and the breakdown by availability of modality B. The `ap` column scores the mean prediction across seeds. The `ap_mean` column averages the five individual scores.
- [seeds.csv](results/seeds.csv) and [differences.csv](results/differences.csv) separate training variability from uncertainty across test subjects.
- [node_changes.csv](results/node_changes.csv) records the logistic and graph ranks of every test node. Filter to `label = 1` and `change != 0` to see the recoveries and losses.
- [manifest.json](results/manifest.json) records the configuration, validation split, selected epochs and final model choice.

## Implementation choices

Each adjacency matrix is only 68 × 68, so I used dense NumPy operations for [GraphSAGE](src/gnn.py). The [core tests](tests/test_core.py) check the gradients against finite differences. The matrix files carry no row labels. I use the supplied node order, 0–67, and check the tabular data against that order before training.

The graph model and logistic regression use the same node features and B availability flag in the joint comparison. The simulation enters at the fusion stage. Only `b01` uses `resected` and `engel_1_seizure_free`. The true number of abnormal nodes determines the evaluation cutoff for Dice and never enters the model.

## Acknowledgement

AI was used to run checks, draft the documentation and to improve code quality.
