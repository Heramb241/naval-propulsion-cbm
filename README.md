# Condition-Based Maintenance of a Naval Propulsion Plant
This project predicts how worn the compressor and the gas turbine of a frigate propulsion plant are, using simulated sensor data. The models are tested on wear states they have never seen, including the most worn ones. A Streamlit dashboard shows the predictions next to the true wear and the sensor curves.

# Setup
Needs Python 3.11 or newer.

1. Clone the repository and open a terminal in its folder.
2. Download the dataset zip from https://archive.ics.uci.edu/dataset/316. It is not included here.
3. Copy `data.txt` and `Features.txt` from the zip into a folder named `data` in the repository root.
4. Copy `config.example.json` to `config.json`.
5. Run:

```
pip install -r requirements-dev.txt
pytest
python src/pipeline.py
python src/train.py
python src/evaluate.py
streamlit run app.py
```

Tests that need the dataset or the trained models are skipped until those exist, so run `pytest` again after training to run all of them.

# Data
11,934 rows with 16 input channels and 2 targets: the decay coefficients of the compressor (kMc, 0.95 to 1.0) and the turbine (kMt, 0.975 to 1.0), where 1.0 is as new. There are no missing values.

- **Dropped columns:** T1 (compressor inlet temperature, always 288) and P1 (compressor inlet pressure, always 0.998). A constant column carries no information.
- **Load dominates:** lever position explains 97 to 100% of the variance of every channel. Wear only shifts the signals a little.

# Splits
A wear state is one pair of compressor (kMc) and turbine (kMt) decay coefficients. Each of the 1,326 wear states appears at 9 lever positions.

- **Group (main split):** 20% of the wear states are held out, with all 9 rows of a state on the same side.
- **Most worn:** all states with kMc below 0.96 are held out, to test outside the training range.
- **Random:** 20% of the rows are held out at random. It leaks wear states into the test set and is only here for comparison.

# Models
`train.py` trains one model per target on the training side of the group split: linear regression as the baseline (scaled inside a pipeline), random forest and gradient boosting. The two tree models are tuned with a small grid and 3-fold `GroupKFold`, so no wear state is shared between folds. Models are saved to `src/outputs/models/`. Training takes about a minute.

Cross-validation MAE on the training wear states (the test states are not used here):

| Model | kMc | kMt |
|---|---|---|
| Linear regression | 0.00457 | 0.00170 |
| Random forest | 0.00056 | 0.00042 |
| Gradient boosting | 0.00081 | 0.00055 |

# Results
`evaluate.py` scores the tuned models on the test rows of each split and writes `results/metrics.csv` and `results/plots/`. The group split is the main result.

| Split | Model | kMc MAE | kMc R² | kMt MAE | kMt R² |
|---|---|---|---|---|---|
| group | linear | 0.00462 | 0.839 | 0.00164 | 0.913 |
| group | random_forest | 0.00048 | 0.995 | 0.00031 | 0.993 |
| group | gradient_boosting | 0.00077 | 0.995 | 0.00048 | 0.991 |
| random | linear | 0.00453 | 0.841 | 0.00167 | 0.912 |
| random | random_forest | 0.00047 | 0.996 | 0.00031 | 0.993 |
| random | gradient_boosting | 0.00075 | 0.995 | 0.00052 | 0.990 |
| most_worn | linear | 0.00758 | -8.913 | 0.00201 | 0.878 |
| most_worn | random_forest | 0.00676 | -7.005 | 0.00262 | 0.567 |
| most_worn | gradient_boosting | 0.00520 | -3.357 | 0.00206 | 0.767 |

![Predicted vs. true decay for the best model](results/plots/predicted_vs_true.png)

- **Random vs. group:** the scores are almost the same, although the random split shares 1,135 wear states between train and test. A likely reason is that the wear states lie on a fine grid, so a held-out state still has close neighbours in the training data.
- **Most worn:** the errors rise clearly, for the random forest from 0.00048 to 0.00676 on kMc. A random forest cannot predict below the lowest kMc it was trained on. R² for kMc is negative partly because the held-out values cover a very narrow range, so MAE is the better number to compare.
- The model settings were tuned on the group split and reused for the other two, so the most worn result is not completely independent of the tuning.

# Dashboard
`streamlit run app.py` shows one test wear state at a chosen lever position: the predicted and true decay of the compressor and the turbine, a warning line, and the sensor curves next to those of the plant as new. It loads the saved models and does no training, so run `train.py` first.

The warning lines (kMc 0.96 and kMt 0.98, the worst fifth of each simulated wear range) are my own assumption, not a maintenance standard.

# Limits
- The data comes from a simulator, not from a real ship. Real data would add noise, sensor drift, missing values and few failures.
- It covers one plant type, at 9 fixed lever positions.
- Predictions for wear beyond the training range are not reliable, see the most worn split.
- The warning lines are an assumption.

# Attribution
Dataset, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

A. Coraddu, L. Oneto, A. Ghio, S. Savio, D. Anguita, and M. Figari. "Condition Based Maintenance of Naval Propulsion Plants," UCI Machine Learning Repository, 2014. [Online]. Available: https://doi.org/10.24432/C5K31K.
