# Team 05 | First-order delivery and repeat purchasing

CISC7204 Class B, University of Macau

This repository accompanies the Team 05 Moodle project archive. We evaluated whether early delivery and review information adds predictive value for 180-day repeat purchasing on Olist. The UCI Online Retail II section is a separate retail segmentation analysis.

## What is here

- `Team05_Executed_Analysis.ipynb` contains the notebook code and visual design discussion. The course archive includes the executed copy.
- `results/figures/` contains the seven exhibits. `results/test_metrics.csv` and `results/cohort_rule_reconciliation.csv` record aggregate outputs.
- `DATA_DICTIONARY.md` explains the cleaned data fields.

The delivered-order run contains 48,642 eligible customers and 766 repeat purchasers. The held-out set has 9,729 customers. The gain over the controls is small. Comparison with the report requires checking both the order definition and model split.

## Reproduce the notebook

Install the packages with `python -m pip install -r requirements.txt`. Obtain Olist from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and Online Retail II from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii). The course ZIP includes the cleaned order and customer features and a runner. With those files and the original Olist CSVs in a single input directory, set `TEAM05_DATA` to that directory and `TEAM05_UCI` to the UCI workbook before starting Jupyter. The source ZIP uses the same layout described in its README.

## Selected figures

![Repeat purchasing rates by group](results/figures/02_group_repeat_rates.png)

![Held-out average precision with uncertainty](results/figures/06_model_average_precision.png)
