# Day-27 OULAD early-warning project

DSAI 5101 · Principles of Data Science and Machine Learning · University of Doha for Science and Technology

This project predicts whether a student-module registration will later fail or withdraw, using only information available by day 27 of the module. It uses the Open University Learning Analytics Dataset (OULAD).

## Files

| File | Contents |
|---|---|
| `oulad_early_risk_prediction.ipynb` | Data loading, cleaning, cohort construction, exploratory analysis, feature engineering (Parts 1–6), and the reference logistic-regression analyses (Parts 7–10), including the feature-set ablation used in the report. |
| `Model_Exploration.ipynb` | The seven-model comparison on the same 75 features with student-grouped 5-fold cross-validation, the with/without-score sensitivity check, the final CatBoost model and the 2014J temporal benchmark, followed by the CatBoost diagnostics: student-level bootstrap intervals and paired model comparisons, module and subgroup audits, returning students, adviser capacity and SHAP values. It re-runs Parts 1–6 of the first notebook automatically. |
| `Outputs/` | Derived data written by the EDA notebook (`oulad_day27_eda_handoff.csv`, `oulad_eda_hypotheses.csv`); `oulad_early_risk_prediction.ipynb` is the script that produces them from the raw OULAD tables. |
| `OULAD-Early-Risk-Dashboard.html` | Interactive summary of the results; open it in any browser. |
| `requirements.txt` | Python packages. |

## Data

Download OULAD (CC BY 4.0) from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/349 (direct zip: https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip). Dataset description from the Open University: https://research.stem.open.ac.uk/ouanalyse/dataset/

Unzip the seven CSV files (`assessments.csv`, `courses.csv`, `studentAssessment.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `vle.csv`) into a folder named `Dataset/` in the repository root. The folder is excluded from Git because `studentVle.csv` is about 450 MB.

The unit of analysis is one student registration in one module presentation. Registrations whose withdrawal was already known by day 27 are excluded (5,040), leaving 27,553. Fail and withdrawn form the at-risk class (44.16%); pass and distinction form the successful class.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

1. Open `oulad_early_risk_prediction.ipynb` and choose **Kernel › Restart & Run All**.
2. Open `Model_Exploration.ipynb` (in the same folder) and choose **Kernel › Restart & Run All**. The neural-network and CatBoost searches dominate the runtime; a full run takes roughly an hour on a laptop.

The random seed is fixed at 42. CatBoost's multithreaded training is not bit-identical across machines, so the development threshold can differ slightly (0.3449 in the report, 0.3479 in a Linux re-run). Ranking results (ROC-AUC 0.7772, PR-AUC, Brier, capacity, SHAP, module audit) are unchanged; threshold-based metrics move by less than 0.005.

## Method summary

- Development data: presentations 2013B, 2013J and 2014B (18,334 registrations). Temporal benchmark: 2014J (9,219 registrations).
- Every model uses the same 75 features; gender, disability, age, deprivation and a deprivation-missing flag are excluded from the inputs and used only for subgroup monitoring.
- `StratifiedGroupKFold` keeps each student on one side of every fold.
- Each model's threshold maximises F1 on its development out-of-fold predictions and is then fixed for 2014J.
- Final model: CatBoost (highest development ROC-AUC, 0.7950 ± 0.0012). On 2014J: ROC-AUC 0.7772, PR-AUC 0.7296, Brier 0.1845, F1 0.6642, recall 0.7725, precision 0.5826 at threshold 0.3449.

## Interpretation and ethics

Risk scores and feature importances describe predictive associations, not causes. Scores should prompt supportive human outreach, never penalties. The score-based model assumes early assessments are graded by day 27; the 73-feature score-free model (2014J ROC-AUC 0.7570) is the fallback. The 2014J presentations were inspected during earlier project iterations, so results should be confirmed on a new cohort before any deployment.
