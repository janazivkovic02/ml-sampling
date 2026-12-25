# ML-assisted sampling
 
This project looks at how a machine-learning model can help when we collect a survey sample to estimate a parameter. The parameter is defined by an M-estimation problem: we predict Y from X, and we want to estimate a parameter of Y, here the mean annual income. The main idea comes from *Active Statistical Inference* (Zrnic & Candès, 2024). A predictive model f tells us which units are most worth sampling, and its predictions are then used in the estimate. Its robust extension, *Robust Sampling for Active Statistical Inference* (Li, Zrnic & Candès, 2025, [code](https://github.com/lphLeo/Robust-Active-Statistical-Inference)), is the version applied here. *Prediction-powered inference* (Angelopoulos et al., 2023) is the general motivation for using ML predictions in statistical inference.
 
The project implements a simulation on the ACS census data (folktables) that compares how the methods below behave.
 
## Methods compared side by side
 
| Group | Method |
| --- | --- |
| Classical statistics | linear model with uniform sampling (main baseline); sample mean; Hájek estimator (weighted by 1/π, no model predictions) |
| Model-guided sampling | active sampling (batch); robust active sampling |
 
Population: ACS California 2019. Models are trained on ACS California 2018.
 
## Project structure
 
```
ml-sampling/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py                 
│   ├── models.py              
│   ├── estimators.py           
│   └── robust_optimizer.py             
├── 01_data_analysis.ipynb     
├── 02_results_of_modeling.ipynb    
├── 03_results_of_simulation.ipynb
├── data/                   
├── models/                    
├── results/                   
└── figures/                 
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

## Conclusion of simulation study

The methods differ in where they use the auxiliary information X: in the estimate, in the choice of the sample, or in both. The table shows the share of the survey budget each method saves relative to the plain sample mean, i.e. how many fewer people it needs for an interval of the same width (average over n; higher is better). Each setting has 1,000 trials. California uses n = 250 to 5,000 and Indiana n = 250 to 2,000.

### California

The main classical baseline is a linear model with uniform sampling, because it uses the same features and the same training data as boosting. With the gradient-boosting model, the ML-assisted estimator under uniform sampling gave intervals about 5% narrower than the linear baseline. That corresponds to roughly 10% of the survey budget saved relative to the linear baseline and about 38% relative to the plain sample mean. Active sampling was slightly narrower than robust sampling throughout (by about one percentage point), which reflects the small price of robustness when the error model is informative.

The width reduction from predictions followed theory closely: for all four predictors, the ratio of uniform to sample-mean width matched √(1 − R²) to three decimals. Random forest, boosting and the MLP performed almost identically, while the linear model lagged behind.

Neyman allocation is the strongest classical competitor. It uses ten strata based on the linear model's predictions, with the income spread in each stratum taken from 2018 data, and it clearly beats boosting with uniform sampling. Compared with Neyman allocation, active sampling with boosting saves 7–14% of the budget and robust sampling 5–12%, much less than the third saved relative to uniform sampling. The saving shrinks as n grows, partly because the stratified standard error includes a finite population correction and the ML-assisted one does not. With the linear model, active sampling is no better than Neyman allocation. 

### Indiana: models from another state

The California models were applied to Indiana (ACS 2019) without retraining, and Indiana incomes were not used for tuning. The models overestimate income there by about $11,000–14,000 on average, and the R² of boosting falls from 0.38 to 0.28. The ML-assisted estimates nevertheless stay nearly unbiased, with coverage of 0.88–0.93, because the labelled sample corrects the model's error.

The cost is precision. Active sampling with boosting is still about 18% narrower than uniform sampling, but it no longer beats Neyman allocation, whose intervals are 1–5% narrower. Part of that gap again comes from the finite population correction, so the two are roughly equal in Indiana.

### Summary

The ML-assisted methods remained valid in both populations. Their advantage over a good classical design was modest in California and disappeared in Indiana, where the model was less accurate.

## Use of AI tools

I used Claude (Anthropic) as a coding assistant during this project, mainly for debugging, and git/repository setup.
The statistical methodology, choice of models, and interpretation of results are my own.