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
 