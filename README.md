# Layoff Analysis and Modelling

**Exploring and Modelling Tech Layoffs, March 2020 – December 2022**

## Overview

This project analyses 876 layoff events from 772 companies in 32 countries, recorded between March 2020 and December 2022. It cleans the data, explores which companies, industries and locations were hit hardest, measures correlations, groups layoff sizes with k-means, and tries random forest, linear regression and naive Bayes models to predict how many people a company lays off. A Power BI dashboard summarises the findings.

## Repository layout

| Path | Content |
| --- | --- |
| `LayOffAnalysis.ipynb` | All code (R), with outputs |
| `LayOffAnalysis.R` | The same analysis as a plain R script |
| `Layoffs.csv` | The dataset |
| `Visualizations/` | Plots from the notebook and the Power BI dashboard |
| `analysis/layoff_analysis.py` | Extended analysis in Python: 14 new figures, leak-free models, time-based validation |
| `analysis/results.json`, `analysis/model_comparison.csv` | Numbers behind the extended analysis |
| `Visualizations/extended/` | Figures from the extended analysis |
| `LICENSE` | MIT |

## Dataset

| File | Rows × columns | Columns | Dates |
| --- | --- | --- | --- |
| `Layoffs.csv` | 876 × 9 | company, location, industry, total_laid_off, percentage_laid_off, date, stage, country, funds_raised | 12 Mar 2020 – 9 Dec 2022 |

The data covers 27 industries. Missing values (8 in total) are replaced with 0.

## How to run

1. Install R and RStudio (or Jupyter with the R kernel)
2. Install the packages: `install.packages(c("tidyverse", "wordcloud", "corrplot", "caret", "NbClust", "randomForest", "e1071"))`
3. Change the path in `read.csv("/content/Layoffs.csv")` to `Layoffs.csv`
4. Run `LayOffAnalysis.R` or the notebook top to bottom

## Notebook structure

| Section | Content |
| --- | --- |
| Data cleaning | Summary, missing values, box plots, duplicate check, column renaming |
| EDA | Top 5 companies and industries by people laid off, company word cloud |
| Correlation | Correlation matrix as a circle plot and a heat map |
| Feature engineering | Combined feature, log transform, standard scaling, label-encoded location, industry and stage |
| Split | First 70% of rows for training (613), last 30% for testing (263) |
| Models | k-means clustering, random forest, linear regression, naive Bayes |

## Key results

| Question | Method | Result |
| --- | --- | --- |
| Do bigger-funded companies lay off more people? | Pearson correlation | r = 0.17: only a weak link between funds raised and layoffs |
| Do layoff sizes fall into groups? | k-means (k = 3, chosen by NbClust majority vote) | 838 small events (mean 126 people), 36 large (mean 1,752) and 2 very large (mean 10,500) |
| Can we predict how many people are laid off? | Random forest (500 trees) | Test RMSE 221; 32.6% of variance explained |
| | Linear regression on funding stage | Test RMSE 355; R² = 0.09, so stage alone explains little |

The largest single events are Meta (11,000 people), Amazon (10,000) and Uber (7,525).

## Results in figures

**The Power BI dashboard** shows layoffs by country, company, location and funding stage. The SF Bay Area and post-IPO companies account for the most people laid off.

![Layoff dashboard](Visualizations/Layoff%20Dashboard.png)

**Three layoff-size clusters**: most events are small, with a few very large ones.

![K-means clustering](Visualizations/K-Means%20Clustering.png)

**Correlations between the numeric columns are weak.**

![Correlation matrix](Visualizations/coorelation%20matrix.png)

## Extended analysis (Python)

`analysis/layoff_analysis.py` adds new figures and a more careful modelling setup. Run it from the repository root:

```
pip install -r analysis/requirements.txt
python analysis/layoff_analysis.py
```

What changed compared with the R notebook:

- **Missing counts are dropped, not set to 0.** An unknown layoff count is not zero people. One duplicate row is removed, leaving 868 events with complete counts and funding.
- **Log target.** Event sizes are heavily skewed (median 75, maximum 11,000), so models predict log(people laid off).
- **No leaked feature.** The `funds_raised + laid_off` feature is gone.
- **Time-based validation.** The rows are stored newest first, so the notebook's "first 70%" trains on late 2022 and tests on 2020. Here the data is sorted by date, trained on events up to 2 Aug 2022 and tested on the later 261 events. Rolling-origin cross-validation (5 folds) is reported alongside.
- **Models are compared with and without `percentage_laid_off`**, since that value is only known once the layoff is announced.

### New figures

| Figure | What it shows |
| --- | --- |
| `01_monthly_timeline` | People laid off and events per month: the Covid wave in spring 2020 and the November 2022 peak (48,214 people) |
| `02_industry_country_totals` | Top industries and countries. Transportation, Retail and Consumer lead; the US accounts for 139,989 of the people |
| `03_industry_quarter_heatmap` | When each industry was hit, by quarter |
| `04_event_size_distribution` | Log-scale histogram of event sizes and the share of workforce cut |
| `05_concentration_lorenz` | Lorenz curve: the largest 10% of events make up 60% of all layoffs (Gini 0.70) |
| `06_top_companies_lollipop` | Top 15 companies |
| `07_funding_stage` | Event size and depth of cuts by funding stage |
| `08_funding_vs_layoffs` | Funding against layoffs on log axes, with a fitted line |
| `09_shutdowns_by_year` | Events where the whole workforce was laid off (36 in total) |
| `10_clustering_validation` | Elbow plot, silhouette scores and a PCA view of the clusters |
| `11_model_comparison` | Test and rolling-CV error for each model |
| `12_best_model_diagnostics` | Predicted against actual, and residuals |
| `13_permutation_importance` | Which features the model relies on |
| `14_large_event_classifier` | ROC and precision-recall curves for events of 500+ people |

![Monthly timeline](Visualizations/extended/01_monthly_timeline.png)

![Industry by quarter](Visualizations/extended/03_industry_quarter_heatmap.png)

![Model comparison](Visualizations/extended/11_model_comparison.png)

### Findings

- **The raw correlation hides the real link.** Funds raised and layoffs correlate at only r = 0.17 on raw values because a few huge companies dominate. On log scales the correlation is r = 0.53 (Spearman 0.55), so bigger-funded companies do cut more people.
- **Clusters.** Silhouette picks k = 3 (score 0.36): 441 small cuts at lightly funded companies (median 38 people), 365 larger cuts at well-funded companies (median 180), and 62 shutdowns where the whole workforce went.
- **Predicting size is hard.** On the later test events, the best models reach an RMSE of about 0.96 on the log scale against 1.24 for a median baseline, an R² of about 0.34 on the log scale. In practice a prediction is typically off by a factor of 2.6. Random forest, ridge and gradient boosting are within noise of each other.
- **Funding and stage matter most.** Permutation importance ranks funds raised first, then funding stage, then percentage of workforce cut. Industry and time add almost nothing once those are known.
- **Large events are easier to flag.** Classifying events of 500+ people (11% of the test set) gives an ROC AUC of 0.86 for both a random forest and logistic regression, with average precision 0.59 against a base rate of 0.11.

Full numbers are in `analysis/results.json` and `analysis/model_comparison.csv`.

## Notes

The random forest uses every column, including a feature built as `funds_raised + laid_off`, which contains the target. Its scores are therefore optimistic. The extended analysis above drops that feature and validates on later events.

## Authors

Manju Swaroop V and Sukrutha G
