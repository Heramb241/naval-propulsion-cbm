# Condition-Based Maintenance of a Naval Propulsion Plant
Predict how worn the gas turbine and its compressor are from 16 sensor channels of a frigate propulsion plant, test it honestly on wear states the model has never seen, and show the result in a dashboard a maintenance team could read.

# Reference
A. Coraddu, L. Oneto, A. Ghio, S. Savio, D. Anguita, and M. Figari. "Condition Based Maintenance of Naval Propulsion Plants," UCI Machine Learning Repository, 2014. [Online]. Available: https://doi.org/10.24432/C5K31K.

# Setup
The data is simulated, not from a real ship. It is not in this repository. Download the zip from https://archive.ics.uci.edu/dataset/316 (CC BY 4.0) and put `data.txt` and `Features.txt` in a `data` folder in the repository root. Copy `config.example.json` to `config.json`, then:

```
pip install -r requirements-dev.txt
pytest
python src/pipeline.py
python src/compare_splits.py
python src/train.py
```

# Splits
A wear state is one pair of compressor (kMc) and turbine (kMt) decay coefficients. Each of the 1,326 wear states appears at 9 lever positions.

- **Group (main split):** 20% of the wear states are held out, with all 9 rows of a state on the same side.
- **Most worn:** all states with kMc below 0.96 are held out, to test outside the training range.
- **Random:** 20% of the rows are held out at random. It leaks wear states into the test set and is only here for comparison.

Test results with untuned models, from `compare_splits.py`:

| Split | Shared wear states | Model | kMc MAE | kMc R² | kMt MAE | kMt R² |
|---|---|---|---|---|---|---|
| Random | 1135 | Linear regression | 0.00453 | 0.841 | 0.00167 | 0.912 |
| Random | 1135 | Random forest | 0.00049 | 0.996 | 0.00031 | 0.993 |
| Group | 0 | Linear regression | 0.00462 | 0.839 | 0.00164 | 0.913 |
| Group | 0 | Random forest | 0.00050 | 0.994 | 0.00031 | 0.993 |
| Most worn | 0 | Linear regression | 0.00758 | -8.913 | 0.00202 | 0.878 |
| Most worn | 0 | Random forest | 0.00630 | -5.539 | 0.00262 | 0.567 |

The random and group splits score almost the same here. A likely reason is that the wear states lie on a fine grid, so a held-out state still has close neighbours in the training data. The errors rise clearly on the most worn states. R² for kMc is negative there partly because the held-out kMc values cover a very narrow range, so MAE is the better number to compare.

# Models
`train.py` trains one model per target on the training side of the group split: linear regression as the baseline (scaled inside a pipeline), random forest and gradient boosting. The two tree models are tuned with a small grid and 3-fold `GroupKFold`, so no wear state is shared between folds. Models are saved to `src/outputs/models/`. Training takes about a minute.

Cross-validation MAE on the training wear states (the test states are not used here):

| Model | kMc | kMt |
|---|---|---|
| Linear regression | 0.00457 | 0.00170 |
| Random forest | 0.00056 | 0.00042 |
| Gradient boosting | 0.00081 | 0.00055 |
