# ML-assisted sampling
 
This project looks at how a machine-learning model can help when we collect a survey sample to estimate a parameter. The parameter is defined by an M-estimation problem: we predict Y from X, and we want to estimate a parameter of Y, here the mean annual income. The main idea comes from *Active Statistical Inference* (Zrnic & Candès, 2024). A predictive model f tells us which units are most worth sampling, and its predictions are then used in the estimate. The batch version of the method, where the inclusion probabilities are fixed before sampling, is applied here. *Prediction-powered inference* (Angelopoulos et al., 2023) is the general motivation for using ML predictions in statistical inference.
 
The project implements a simulation on the ACS census data (folktables) that compares how the methods below behave.
 
## Methods compared side by side
 
| Group | Method |
| --- | --- |
| Classical statistics | linear model with uniform sampling (main baseline); sample mean |
| Classical stratified sampling | Neyman allocation (10 strata based on the linear model's predictions) |
| Model-guided sampling | active sampling (batch) |
 
Populations: ACS California 2019 (main simulation) and ACS Indiana 2019 (to test the models in a different state). Models are trained on ACS California 2018 only, except for one additional MLP that is fine-tuned on 1,000 people from ACS Indiana 2018.
 
## Project structure
 
```
ml-sampling/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py                 
│   ├── models.py              
│   └── estimators.py           
├── 01_data_analysis.ipynb     
├── 02_training.ipynb    
├── 03_simulation.ipynb
└── 04_transfer_indiana.ipynb             
```

## Setup
 
```bash
git clone <repo-url>
cd ml-sampling
pip install -r requirements.txt
```
 
## Data
 
The ACS PUMS files for California and Indiana, 2018 and 2019, are downloaded with folktables and saved in `data/`, which is gitignored:
 
```python
from src.data import load_year
load_year(2018)
load_year(2019)
load_year(2018, state="IN")
load_year(2019, state="IN")
```
 
The first run downloads about 100 MB per year. Later runs read the copy saved in `data/`.

## Conclusion of simulation study

The methods differ in where they use the auxiliary information X: in the estimate, in the choice of the sample, or in both. Budget saved means how many fewer people a method needs, in percent, to get an interval of the same width as the method it is compared with. Each setting has 1,000 trials. California uses n = 250 to 5,000 and Indiana n = 250 to 2,000.

### California

The main classical baseline is a linear model with uniform sampling, because it uses the same features and the same training data as boosting. With the gradient-boosting model, the ML-assisted estimator under uniform sampling gave intervals about 5% narrower than the linear baseline. That corresponds to roughly 10% of the survey budget saved relative to the linear baseline and about 38% relative to the plain sample mean.

The width reduction from predictions followed theory closely: for all four predictors, the ratio of uniform to sample-mean width matched √(1 − R²) to three decimals. Random forest, boosting and the MLP performed almost identically, while the linear model lagged behind.

Neyman allocation is the strongest classical competitor. It uses ten strata based on the linear model's predictions, with the income spread in each stratum taken from 2018 data, and it clearly beats boosting with uniform sampling. Compared with Neyman allocation, active sampling with boosting saves 7–14% of the budget, much less than the third saved relative to uniform sampling. The saving shrinks as n grows, partly because the stratified standard error includes a finite population correction and the ML-assisted one does not. With the linear model, active sampling is no better than Neyman allocation. 

### Indiana: models from another state

The California models were applied to Indiana (ACS 2019) without retraining, and Indiana incomes were not used for tuning. The models overestimate income there by about $11,000–14,000 on average, and the R² of boosting falls from 0.38 to 0.28. The ML-assisted estimates nevertheless stay nearly unbiased, with coverage of 0.88–0.93, because the labelled sample corrects the model's error.

The cost is precision. Active sampling with boosting is still about 18% narrower than uniform sampling, but it no longer beats Neyman allocation, whose intervals are 1–5% narrower. Part of that gap again comes from the finite population correction, so the two are roughly equal in Indiana.

### Indiana: fine-tuning the California MLP

As a transfer-learning test, training of the California MLP was continued on a random sample of 1,000 people from ACS Indiana 2018. The fine-tuned MLP was then compared with the unchanged one on Indiana 2019. The error model û and the sampling parameter τ were kept from California, so only the predictions f(X) differ.

| Indiana 2019 | Unchanged MLP | Fine-tuned MLP |
| --- | --- | --- |
| R² | 0.315 | 0.363 |
| R² after removing the mean error | 0.345 | 0.363 |
| Mean residual (Y − f) | −$10,676 | +$1,732 |
| Interval width, active sampling, n = 250 | 8,536 | 8,139 |
| Interval width, active sampling, n = 2,000 | 3,160 | 3,047 |

Fine-tuning removed most of the overestimation, but intervals became only 3–5% narrower, under both uniform and active sampling. The gain is small because the ML-assisted estimate already corrects a constant error in the model.

### Summary

The ML-assisted methods remained valid in both populations. Their advantage over a good classical design was modest in California and disappeared in Indiana with the boosting model, which was less accurate there. Fine-tuning the MLP on a small Indiana sample recovered a small advantage for n up to 1,000, at the cost of 1,000 additional labels from 2018.

## Use of AI tools

I used Claude (Anthropic) as a coding assistant during this project: for debugging, git/repository setup and drafting parts of the text.