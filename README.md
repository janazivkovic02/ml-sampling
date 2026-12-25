# ML-assisted sampling

Author: Jana Živković

Can a machine-learning model make a survey cheaper? This project estimates mean annual income from a small sample of people. A model f(X) predicts each person's income from their characteristics X, and the predictions are used in two places:

1. **in the estimate**: predictions are averaged over the whole population, then corrected with the true incomes of the sampled people;
2. **in the choice of the sample**: people whose income is hard to predict are sampled more often.

The method is the batch version of [*Active Statistical Inference*](https://arxiv.org/abs/2403.03208) (Zrnic & Candès, 2024), where the inclusion probabilities are fixed before sampling. It is compared with classical methods in a simulation on US census data (ACS).

**Main result:** in California, active sampling gives intervals about 7% narrower than Neyman allocation, the strongest classical method here, which saves 13–15% of the survey budget. In Indiana, with the same California model, the two are practically equal.

## Methods

| Method | Name in the code | Sample | Uses a model for |
| --- | --- | --- | --- |
| Sample mean | `sample_mean` | uniform | nothing |
| Linear model, uniform sampling (main baseline) | `uniform_linear` | uniform | the estimate |
| ML-assisted, uniform sampling | `uniform` | uniform | the estimate |
| Neyman allocation | `neyman` | stratified, 10 strata | the strata (linear model) |
| ML-assisted, active sampling | `active` | more often where the model is uncertain | the estimate and the sample |

The ML-assisted estimate of the population mean is

θ̂ = (1/N) Σ [ f(Xᵢ) + (Yᵢ − f(Xᵢ)) · ξᵢ / πᵢ ],

where ξᵢ = 1 if person i is sampled and πᵢ is their inclusion probability. For active sampling, πᵢ is proportional to (1 − τ) · û(Xᵢ) + τ. Here û(X) is a second model that predicts the size of the error |Y − f(X)|, scaled to have mean 1, and τ mixes in some uniform sampling.

Four models are used for f: linear regression, random forest, gradient boosting (XGBoost) and a neural network (MLP).

## Data and split

The data are [ACS PUMS](https://www.census.gov/programs-surveys/acs/microdata.html) person records, downloaded with [folktables](https://github.com/socialfoundations/folktables). They include people older than 16 with income above $100 and positive working hours. The features are age, type of employment, education, marital status, occupation, weekly hours, sex and race.

| Data | People | Used for |
| --- | --- | --- |
| California 2018, `fit` (60%) | 117,399 | training f, with 5-fold cross-validation |
| California 2018, `u` (20%) | 39,133 | training û on the errors of f |
| California 2018, `cal` (20%) | 39,133 | choosing τ, the strata and the Neyman allocation |
| Indiana 2018, random sample | 1,000 | fine-tuning the MLP for Indiana |
| California 2019 | 197,193 | population for the main simulation |
| Indiana 2019 | 35,222 | population for the transfer test |

The three California 2018 parts do not overlap, so τ is chosen on people that neither f nor û has seen. In 2019, X is known for everyone, but Y is used only for sampled people and to check the results.

The target is the unweighted mean of these records. Survey weights (`PWGTP`) are not used, so it is not an official estimate of mean income in either state.

## Results

Each setting was repeated 1,000 times, with n from 250 to 5,000 in California and from 250 to 2,000 in Indiana. The table shows n = 1,000: the mean width of the 90% confidence interval in dollars, and its coverage.

| Method | California: width | California: coverage | Indiana: width | Indiana: coverage |
| --- | ---: | ---: | ---: | ---: |
| Sample mean | 9,521 | 0.919 | 6,320 | 0.891 |
| Linear model, uniform sampling | 7,904 | 0.896 | 5,592 | 0.889 |
| Boosting, uniform sampling | 7,484 | 0.902 | 5,367 | 0.885 |
| Neyman allocation | 6,487 | 0.895 | 4,394 | 0.887 |
| Boosting, active sampling | **6,053** | 0.888 | 4,359 | 0.892 |
| MLP, active sampling | **6,045** | 0.893 | 4,309 | 0.890 |
| Fine-tuned MLP, active sampling | – | – | **4,134** | 0.892 |

![Interval width relative to the sample mean, California and Indiana](figures/indiana.png)

*Interval width divided by the width for the sample mean (lower is better), with boosting as the model for `uniform` and `active`. Left: California. Right: Indiana. The labels in the plot are in Serbian.*

## Conclusion

- **Choosing whom to sample matters more than a better model.** In California, replacing the linear model with boosting narrows the intervals by about 5%. Switching boosting from uniform to active sampling narrows them by a further 19–20%.
- **A good classical design is hard to beat.** Active sampling with boosting saves 13–15% of the budget compared with Neyman allocation, meaning that it needs that many fewer people for the same interval width. With the linear model, active sampling is no better than Neyman allocation.
- **The advantage depends on model accuracy.** In Indiana, the R² of boosting falls from 0.38 to 0.28 and it overestimates income by about $11,900 on average. The estimates still have little bias, because the sample corrects the model, but the advantage over Neyman allocation disappears (the difference is under 1%).
- **Fine-tuning helps a little.** Fine-tuning the MLP on 1,000 people from Indiana 2018 makes its intervals 4–5% narrower with active sampling, and about 6% narrower than Neyman allocation. This does not count the cost of the 1,000 extra labels.
- **Coverage is mostly close to the nominal 90%.** It is 0.88–0.92 in California and 0.86–0.91 in Indiana. The lowest values, 0.864 (uniform) and 0.874 (active), are for the fine-tuned MLP at n = 2,000, so its intervals there are somewhat too narrow.

## How to run

```bash
git clone https://github.com/janazivkovic02/ml-sampling
cd ml-sampling
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order, because each one uses files saved by the earlier ones. The data are downloaded on the first run (about 100 MB per year) and saved in `data/`. The trained models are in the repository, in `models/`; running `02_training.ipynb` trains them again and overwrites them. Data and results are not in the repository; the notebooks create them.

```
ml-sampling/
├── 01_data_analysis.ipynb      data overview
├── 02_training.ipynb           trains f and û, predicts 2019
├── 03_simulation.ipynb         main simulation, California 2019
├── 04_transfer_indiana.ipynb   Indiana 2019 and fine-tuning
├── src/
│   ├── data.py                 loads and filters the ACS data
│   ├── models.py               2018 split, training, prediction
│   ├── estimators.py           estimates, intervals, sampling rules
│   └── simulation.py           simulation shared by notebooks 03 and 04
├── models/                     trained models and the 2018 split
├── figures/indiana.png         plot shown above
└── requirements.txt
```

The notebooks and code comments are in Serbian.

## References

- Zrnic, T. & Candès, E. J. (2024). [*Active Statistical Inference*](https://arxiv.org/abs/2403.03208). ICML 2024.
- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. & Zrnic, T. (2023). [*Prediction-powered inference*](https://arxiv.org/abs/2301.09633). Science, 382, 669–674.

## Use of AI tools

I used Claude (Anthropic) as a coding assistant during this project: for debugging, git/repository setup and drafting parts of the text.
