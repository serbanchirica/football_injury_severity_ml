
# Football Injury Severity Classification
### Machine Learning Applied to Professional Football

Master's dissertation exploring injury severity in professional football through machine learning, statistical analysis and clinical interpretation.

## Dataset

- 15,603 injury records
- Five European leagues: Premier League, La Liga, Bundesliga, Serie A and Ligue 1
- Player demographics, playing position and performance indicators

### Injury Severity Classification

| Severity | Days absent | Records |
|---|---:|---:|
| Mild | 0–7 days | 2,895 |
| Moderate | 8–28 days | 7,297 |
| Severe | Over 28 days | 5,411 |

![Injury Severity Distribution](figures/fig4_severitate_distributie.png)

## Methodology

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Stratified 80/20 train-test split
- Logistic Regression
- Random Forest Classification
- Model evaluation and feature importance
- Clinical and biomedical interpretation

## Machine Learning Results

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 76.48% |
| Random Forest | 77.06% |
| Random Forest without Games Missed | 46.62% |

![Model Comparison](figures/fig10_comparatie_cu_fara_games_missed.png)

## Data Leakage and Feature Importance

The exclusion of Games Missed resulted in a substantial decrease in model performance, highlighting the importance of distinguishing retrospective classification from prospective prediction.

Without Games Missed, player age became the most important feature in the Random Forest model.

![Feature Importance](figures/fig12_feature_importance_fara_games_missed.png)

## Clinical Analysis

The descriptive analysis explores injury severity across playing positions, competitions and injury types.

Hamstring injuries were the most frequently recorded severe injury type in the dataset.

![Severe Injuries](figures/fig15_top_leziuni_severe.png)

## Limitations

- Games Missed is a post-injury variable and is unsuitable for prospective severity prediction.
- The model without this variable did not outperform the majority-class accuracy baseline of approximately 46.8%.
- Further temporal and player-level validation is required.
- The findings are exploratory and do not constitute a validated clinical prediction tool.
- The original dataset is not included in this repository.

## Technologies

Python | Pandas | NumPy | Scikit-learn | Matplotlib | Seaborn

## Repository Structure

- `scripts/` — Data processing, exploratory analysis and machine learning
- `figures/` — Statistical and clinical visualizations
- `results/` — Model evaluation and research findings

## Author

Șerban Chirică

Football Analytics | Machine Learning | Clinical Bioengineering
