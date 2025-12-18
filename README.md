# The Price of Potential  
### Predicting Professional Soccer Player Transfer Fees with Machine Learning

This repository contains my master's capstone project report, **“The Price of Potential: A Data-Driven Approach to Predicting Soccer Player Transfer Fees and the Challenge of Valuing Superstars”**, completed as part of the M.Sc. program in Machine Learning at the Milwaukee School of Engineering (MSOE).

📄 **Full paper:** [The Price of Potential](./The_Price_of_Potential.pdf)

---

## Project Overview

Professional soccer player transfers involve high financial risk, incomplete information, and extreme outcome variance. This project frames **player transfer fee valuation as a supervised regression problem**, leveraging player attributes, performance statistics, and club context to predict transfer fees using machine learning.

The work builds on prior academic research and evaluates multiple modeling strategies to understand:
- What features contribute most to player valuation
- How model performance changes with richer data
- Why elite “superstar” players remain difficult to price accurately

---

## Data Sources

Two primary datasets were integrated:

- **Transfermarkt**  
  Historical player transfer data, including transfer fees, club information, appearances, goals, assists, and player demographics.

- **SoFIFA (EA Sports FIFA series)**  
  Rich player attribute data such as overall rating, potential, work rate, positional skill ratings, and physical traits.

The datasets were joined via fuzzy name matching and birth-year alignment, resulting in ~4,000 labeled transfers suitable for modeling.

---

## Modeling Approach

The problem was approached as a **regression task**, with transfer fee (in Euros) as the target variable. A full experimental pipeline was implemented, including:

- Stratified train/test splitting to preserve transfer-fee imbalance
- Feature engineering (age at transfer, inflation over time, per-90 stats)
- Mean-value imputation and one-hot encoding
- Feature selection using Random Forest importance + SHAP
- Bayesian hyperparameter optimization with **Hyperopt**

### Models Evaluated
- Vanilla XGBoost (Transfermarkt-only features)
- Vanilla XGBoost (Transfermarkt + SoFIFA features)
- Dual-model XGBoost with IsolationForest outlier detection
- Dual-model XGBoost with supervised high/low-value classification

---

## Results

| Model Variant | RMSE (€) | R² |
|--------------|----------|----|
| Transfermarkt-only XGBoost | ~7.77M | 0.716 |
| Combined Dataset XGBoost | ~7.28M | 0.750 |
| Dual XGBoost + IsolationForest | ~7.38M | 0.743 |
| **Dual XGBoost + Classifier (Best)** | **~7.03M** | **0.767** |

While none of the models dramatically outperformed a naïve mean-based baseline, the inclusion of **rich SoFIFA attributes produced the largest performance gain**, highlighting the importance of high-quality feature sets.

A consistent limitation across all models was **systematic underprediction of high-value “superstar” transfers**, reflecting both data scarcity and the difficulty of modeling intangible market factors.

---

## Key Takeaways

- Transfer fee prediction is heavily influenced by data richness, not just model complexity
- Ensemble tree-based models handle heterogeneous soccer data well
- Extreme-value prediction remains the core challenge in sports valuation tasks
- Additional non-performance features (media presence, commercial value) are likely required to meaningfully improve results

---

## Future Work

Potential extensions discussed in the paper include:
- Incorporating external indicators (social media following, merchandise sales, media coverage)
- Explicit modeling of superstar transfers as a separate regime
- Augmenting the dataset with additional high-fee transfer instances

---

## Author

**Jack Schlederer**  
M.Sc. Machine Learning  
Milwaukee School of Engineering  
📧 schlederer3@gmail.com
