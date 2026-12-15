# Adult Census Income Prediction

Predicts whether a person earns more than $50K a year from 1994 US census data ([UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)). It compares five models, tunes XGBoost, explains each prediction with SHAP, checks fairness across groups, and serves the model in a Gradio app.

![The app](docs/app.png)

## Results

Model comparison, 5-fold cross-validation on the 32,561-person training set:

| Model | ROC AUC | Accuracy |
|---|---|---|
| Logistic Regression | 0.907 | 85.2% |
| Random Forest | 0.917 | 86.6% |
| Stacked Random Forest + XGBoost | 0.926 | 87.2% |
| XGBoost, default settings | 0.927 | 87.1% |
| **XGBoost, tuned** | **0.930** | **87.4%** |

Stacking scores no better than XGBoost alone, so the app uses the tuned XGBoost.

The tuned XGBoost was tested once on the official UCI test set of 16,281 people it never saw during training or tuning:

| ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.928 | 86.4% | 69.6% | 75.0% | 0.722 |

Only 24% of people earn more than $50K. With the default 0.5 cut-off, the model misses many of them. So it says ">50K" from a probability of 38% instead. That threshold gave the best F1 in cross-validation, not on the test set. At 0.5, accuracy would be 87.3% but recall much lower.

![Confusion matrix and ROC curve](docs/evaluation.png)

## What drives the predictions

![SHAP feature importance](docs/shap_importance.png)

Age, marital status and relationship (being married), capital gains and education matter most. In the app, every prediction lists the 5 features that pushed it up or down the most.

## Fairness check

The model finds high earners less often in some groups. Recall is the share of real >50K earners it finds:

| Group | Earn >50K in the data | Recall |
|---|---|---|
| Men | 30% | 76% |
| Women | 11% | 68% |
| White | 25% | 76% |
| Black | 11% | 65% |

The data itself is skewed: women and Black people earn >50K far less often in it. Removing `sex` and `race` would not fix the gap, because columns such as relationship (Husband/Wife) carry the same information. A model like this would need these gaps reduced before it is used for decisions such as lending or hiring.

## Data preparation

- **Missing values:** the dataset marks unknown values with `?`. They are read as missing values, which XGBoost handles natively. This affects 2,399 training rows, mostly in workclass, occupation and native country.
- **Dropped columns:** `fnlwgt` is the census sampling weight (how many people a row stands for), not a fact about the person. `education` repeats `education.num`.
- **Categories:** categorical columns use XGBoost's native categorical support, so no label encoding or scaling is needed.

## Run it

```bash
pip install -r requirements.txt

python train.py     # downloads the data from UCI, trains, saves models/ and docs/ charts (about 2 minutes)
python app.py       # the app, at http://127.0.0.1:7860
pytest              # app tests
```

The trained model is already in `models/`, so `python app.py` works without training first.

The app has two tabs:
- **One person:** fill in the form to get a prediction, its probability and the reasons behind it.
- **Batch CSV:** upload a CSV with the dataset's columns to get every row's prediction, downloadable as a CSV.
  - An example file is in `docs/example_batch.csv`.
  - An `income` column is ignored.
  - Unknown or missing values are reported and treated as missing.

## Files

```
census.py           data download, cleaning, model loading
train.py            model comparison, tuning, test-set evaluation, fairness check
app.py              Gradio app
adult.ipynb         analysis: data, model comparison, thresholds, SHAP, errors, fairness
models/             trained XGBoost model and metrics
docs/               charts, screenshot, example CSV
tests/test_app.py   app tests
```
