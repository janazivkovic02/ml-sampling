# ML-assisted sampling
 
This project looks at how a machine-learning model can help when we collect a survey sample to estimate a parameter. The parameter is defined by an M-estimation problem: we predict Y from X, and we want to estimate a parameter of Y, here the mean annual income. The main idea comes from *Active Statistical Inference* (Zrnic & Candès, 2024). A predictive model f tells us which units are most worth sampling, and its predictions are then used in the estimate. Its robust extension, *Robust Sampling for Active Statistical Inference* (Li, Zrnic & Candès, 2025, [code](https://github.com/lphLeo/Robust-Active-Statistical-Inference)), is the version applied here. *Prediction-powered inference* (Angelopoulos et al., 2023) is the general motivation for using ML predictions in statistical inference.
 
The project implements a simulation on the ACS census data (folktables) that compares how the methods below behave.
 
## Methods compared side by side
 
| Group | Method |
| --- | --- |
| Classical statistics | sample mean; GREG (difference / regression estimator) |
| Prediction-powered | PPI; PPI++ |
| Model-guided sampling | active sampling (batch); robust active sampling |
 
Population: ACS California 2019. Models are trained on ACS California 2018.
 
## Project structure
 
```
ml-sampling/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py                 # load_year(2018 / 2019): download via folktables, filter, income in dollars
│   ├── models.py               # train the 4 predictors f and one error model û per predictor on 2018;
│   │                           #   predictions for 2019 -> data/predictions_2019.parquet
│   ├── estimators.py           # sample mean, GREG, ML-assisted estimator; π for uniform / active / robust;
│   │                           #   choice of τ, c, r
│   ├── robust_optimizer.py     # MinMaxOptimizer_l2 from Li, Zrnic & Candès (2025)
│   ├── simulate.py             # main simulation: 1000 trials × 5 n × 14 methods -> results/main.csv
│   └── hurts.py                # "when ML hurts" experiments -> results/hurts.csv
├── 01_data_analysis.ipynb      # data exploration (2018 vs 2019, income distribution)
├── 02_results_of_modeling.ipynb    # predictor and û quality
├── 03_results_of_simulation.ipynb  # all simulation tables and figures, incl. "when ML hurts"
├── data/                       # gitignored: ACS files (downloaded on first run), predictions_2019.parquet
├── models/                     # trained predictors and error models, 2018 split, feature columns
├── results/                    # CSV outputs: scores, main.csv, summary.csv, budget_saved.csv, hurts.csv, ...
└── figures/                    # PNG figures produced by the notebooks
```

## Setup
 
```bash
git clone <repo-url>
cd ml-sampling
pip install -r requirements.txt
```
 
## Data
 
The ACS PUMS files for California 2018 and 2019 are downloaded with folktables and saved in `data/`, which is gitignored:
 
```python
from src.data import load_year
load_year(2018)
load_year(2019)
```
 
The first run downloads about 100 MB per year. Later runs read the copy saved in `data/`.

## Conclustion of simulation study

Across 1,000 trials per setting on the 2019 California ACS population, the ML-assisted estimators produced consistently narrower 90% confidence intervals than the classical estimators, while empirical coverage stayed close to the nominal level (0.876–0.926 across all settings). With the gradient-boosting model, the ML-assisted estimator under uniform sampling gave intervals about 10% narrower than GREG. That corresponds to roughly 20% of the survey budget saved relative to GREG and about 38% relative to the plain sample mean. Model-guided sampling added a further and larger gain: active and robust active sampling were 18–20% narrower than uniform sampling at every budget. They saved about a third of the sample relative to uniform sampling, roughly half relative to GREG and about 60% relative to the sample mean. Active sampling was slightly narrower than robust sampling throughout (by about one percentage point), which reflects the small price of robustness when the error model is informative.

The width reduction from predictions followed theory closely: for all four predictors, the ratio of uniform to sample-mean width matched √(1 − R²) to three decimals. Random forest, boosting and the MLP performed almost identically, while the linear model lagged behind. The additional gain from active sampling varied little across predictors (about 18–19%) and tracked the error model's quality more than the predictor's R². Coverage was slightly below 0.90 at the smallest budget and approached the nominal level as n grew, consistent with the asymptotic theory.

Three exploratory experiments with the boosting model (`src/hurts.py`, `figures/hurts.png`) show where the gains above can break down. First, training the model on the sampled units themselves and reusing them in the estimate destroyed validity: coverage fell to 0.10, 0.31 and 0.66 at n = 250, 1000 and 5000 (200 trials). Two-fold cross-fitting restored it to about 0.90. Second, with shuffled, useless predictions the intervals stayed valid but were wider than the plain sample mean, because the estimator uses λ = 1 and has no guard against a bad model. Third, when û was shuffled after τ and c had been tuned, active and robust sampling were both 20–30% wider than uniform sampling. Only a much larger robustness constant (c = 10) kept robust sampling at the uniform width, at the cost of almost all its gain when û is good.