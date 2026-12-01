# Deal Outcome Prediction

Predicting whether a closed B2B sales deal ends as **Closed Won** or **Closed Lost**, using anonymized HubSpot CRM data from **[SymTrain](https://symtrain.ai)**, a company that sells AI-powered training for customer-service agents. This was the industry-partner final project for **DS 3262** at Vanderbilt University.

**Team:** Yang Yao, Kelly, Sherry

## Why

Sales teams want to know which deal and company characteristics lead to a win, so they can prioritize promising opportunities and forecast more accurately. We framed this as binary classification on historical closed deals.

## Data

The data was an anonymized HubSpot CRM export that SymTrain provided for the course. Company names, sales reps and other identifying or sensitive business fields were masked before it reached students. It had three tables (deals, companies, tickets) plus a mapping file that links them. **The data is not included in this repo.** It was shared for coursework only.

- Deals were joined to companies through the `CompanyToDeals` mapping.
- We kept closed deals only: **424 deals**, of which 266 (62.7%) were lost and 158 (37.3%) were won.

## Method

All the code is in [`deal_outcome_prediction.ipynb`](deal_outcome_prediction.ipynb).

1. **Leakage control:** we dropped every column that encodes or follows the outcome. That includes deal stage, close dates, deal and forecast probability, weighted amounts, time spent in Closed Won/Lost stages, and IDs and names.
2. **Feature cleanup:** we dropped high-cardinality free-text and date fields, and columns that were more than 70% missing. 25 base features remained, one-hot encoded into 332 columns.
3. **EDA:** we looked at class balance, win rate by deal type, and engagement (sessions, pageviews, form submissions). Won deals had about 3× the sessions and about 4× the form submissions of lost deals.
4. **Models:** logistic regression, decision tree and random forest, each evaluated on an 80/20 stratified hold-out split. We then tuned hyperparameters with 5-fold cross-validated F1.

## Results (hold-out test set, n = 85)

| Model | Accuracy | F1 | Precision | Recall | AUC |
|-------|---------:|---:|----------:|-------:|----:|
| Logistic Regression (baseline) | 0.635 | 0.162 | 0.600 | 0.094 | 0.631 |
| Logistic Regression (scaled + class-balanced) | 0.718 | 0.657 | 0.605 | **0.719** | 0.829 |
| Decision Tree | 0.753 | 0.667 | 0.677 | 0.656 | 0.734 |
| Decision Tree (tuned) | **0.776** | **0.678** | 0.741 | 0.625 | 0.770 |
| Random Forest | 0.741 | 0.645 | 0.667 | 0.625 | 0.835 |
| Random Forest (tuned: 200 trees, depth 10, min leaf 2) | 0.765 | 0.643 | **0.750** | 0.563 | **0.848** |

**Takeaways**

- The **tuned decision tree** had the best F1 and accuracy, which made it the strongest model under our main metric.
- The **tuned random forest** had the highest AUC, so it was best at ranking deals by their chance of winning.
- **Baseline logistic regression** mostly predicted the majority class. Scaling the features and balancing the classes raised its recall from 0.09 to 0.72, the highest of any model. That makes it the better pick when catching every winnable deal matters most.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook deal_outcome_prediction.ipynb
```

The notebook expects `anonymized_hubspot_deals.csv`, `anonymized_hubspot_companies.csv`, `anonymized_hubspot_tickets.csv` and `mappings.json` in the same folder. These are not distributed here.
