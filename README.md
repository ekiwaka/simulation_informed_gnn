# Simulation-informed node localisation

Given a weighted graph of 68 regions, which nodes are likely to be abnormal? This project compares a node-wise logistic regression with a weighted GraphSAGE model, then combines the graph predictions with an independent simulation.

[Core experiments](#reproduce-the-results) · [Bonus experiments](#run-the-bonus-experiments) · [Missing files](#rebuilding-missing-files) · [Results](#results) · [Report](REPORT.pdf)

## Reproduce the results

The commands below use Bash or zsh on macOS or Linux. The reference run used Python 3.11.18 on a Macbook. Training runs entirely on CPU. You only need the supplied dataset and the packages in [requirements.txt](requirements.txt).

### 1. Set up Python

If you have access to the GitHub repository, clone it and enter the project directory.

```bash
git clone https://github.com/ekiwaka/simulation_informed_gnn.git
cd simulation_informed_gnn
```

If you downloaded the ZIP, extract it and open the folder containing `src/` and `requirements.txt` instead. Run all remaining commands from that folder.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
source .venv/bin/activate
```

### 2. Place the supplied data

The raw data are excluded from Git. Put the original `DATA_P2.zip` one directory above the project and run the following once. Adjust the filename if your browser added a suffix.

```bash
python -m zipfile -e ../DATA_P2.zip data/
cp -R data/DATA_P2/candidate_package/data/. data/
```

### 2. Place the supplied data

Extract `DATA_P2.zip` and place the `data/` folder from `DATA_P2/candidate_package/` in the root directory of the repository.

The resulting directory structure should be:

```text
simulation_informed_gnn/
├── data/
│   ├── adjacency/
│   ├── modality_A.csv
│   ├── modality_B.csv
│   ├── node_labels.csv
│   ├── region_names.csv
│   ├── simulation_scores.csv
│   └── subjects.csv
├── src/
├── configs/
├── tests/
└── requirements.txt
```

The raw dataset is excluded from git.

### 3. Test the installation

```bash
python -m unittest discover -v
python -m src.cli --mode smoke
```

The core has seven tests. With all eight extensions installed, there are 15. A skipped integration test usually means Python could not find `data/subjects.csv`.

The smoke run uses one seed and three epochs. It writes to `.smoke/` and stops before test evaluation. For a full training and validation run without scoring test subjects, use `python -m src.cli --mode develop`. Its outputs go to `.develop/`.

### 4. Train, evaluate and validate the predictions

```bash
python -m src.cli --data-dir data --config configs/default.json
python -m src.cli --mode check
```

The first command trains from scratch, selects the model on validation subjects and saves the settings before evaluating the test split.

The second command should print `Verified all 1,904 test predictions`. It checks that all 28 test subjects have exactly one prediction per node, sorted by subject and node ID, with finite probabilities in [0, 1].

| Output | What to inspect |
|---|---|
| `predictions.csv` | The three submission columns, `subject_id`, `node_id` and `prob_abnormal` |
| `results/consolidated_results.csv` | Overall performance and separate results for subjects with and without modality B |
| `results/seeds.csv` | Individual runs for seeds 11, 29, 47, 71 and 101 |
| `results/differences.csv` | Paired performance differences and 95% intervals |
| `results/node_changes.csv` | Region names and rank changes relative to logistic regression |
| `results/manifest.json` | Tuning and calibration subjects, selected model, hyperparameters and data fingerprint |
| `figures/` | Precision–recall curves, graph comparisons, missingness and simulation agreement |

## Run the bonus experiments

Run the full core pipeline once before starting. All eight experiments reuse the same fitted models and test scores. They write to separate directories and leave the submitted predictions unchanged.


### Run one experiment or all eight

Run one experiment by its module name. For example, to compare propagation depths, run the following.

```bash
python -m bonuses.b03 --data-dir data
```

To run all eight in order, use this block. It stops at the first error.

```bash
(
  set -e
  for id in 01 02 03 04 05 06 07 08; do
    echo "Running b${id}"
    python -m "bonuses.b${id}" --data-dir data
  done
  python -m src.cli --mode check
)
```

Each module has its own configuration, analysis and results. For example, `bonuses/b03.py` reads `bonuses/b03/config.json` and writes to `bonuses/b03/results/`. The interpretation is in `bonuses/b03/ANALYSIS.md`.

| Module | Experiment | Start with |
|---|---|---|
| `b01` | Intervention overlap and outcome | `association.csv` |
| `b02` | Per-node ensemble uncertainty | `uncertainty.csv` |
| `b03` | One, two and three propagation steps | `dispersion.csv` |
| `b04` | Randomised weights on the original edges | `differences.csv` |
| `b05` | Edge sparsification | `graphs.csv` |
| `b06` | Histogram gradient boosting | `grid.csv` |
| `b07` | Modality dropout versus imputation | `present_intervals.csv` and `absent_intervals.csv` |
| `b08` | Learned graph–simulation fusion | `coefficients.csv` |

Modules `b03` through `b08` also write `consolidated_results.csv`, `seeds.csv` and `differences.csv`. Only `b01` reads the intervention and outcome fields.


## Implementation notes

- **Graph model.** Each node keeps its own embedding and receives a weighted mean of its neighbours’ embeddings. The [NumPy implementation](src/gnn.py) uses dense matrices because each graph is only 68 × 68. The [tests](tests/test_core.py) check the gradients by finite differences.
- **Missing data.** The preprocessing code fills gaps in modality A with training-set means and replaces missing B features with zero after standardisation. A flag identifies the 35 subjects who lack modality B entirely. In the B-only experiment, every node for those subjects receives the training prevalence, so the model cannot rank their regions.
- **Model selection.** The supplied split assigns 84 subjects to training, 28 to validation and 28 to testing. Of the 28 validation subjects, 14 were used for tuning and early stopping and 14 for calibration. The [run manifest](results/manifest.json) records the split, seeds and selected settings.
- **Evaluation.** Average precision and AUROC pool nodes across subjects. Dice uses each subject’s true positive count only during evaluation. The [bootstrap](src/statistical_analysis.py) resamples whole subjects 2,000 times to keep each graph intact.
