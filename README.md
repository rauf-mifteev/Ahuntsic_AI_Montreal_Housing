# Montreal Property Price Prediction — Machine Learning Project

## Project Overview

This project was completed as part of the Artificial Intelligence 2 course (420-316-AH) at Collège Ahuntsic. It explores and compares **three supervised machine learning algorithms** to predict residential property asking prices in Montreal, using real scraped listing data from DuProprio.com.

A significant portion of the work focuses on **data cleaning**. The raw dataset presented several real-world challenges: all columns were stored as strings rather than numbers, price fields contained text contamination, area measurements mixed square feet and square metres, and one column had nearly 80% missing values. Six cleaning techniques were applied before any modelling could begin.

Three regression models were trained and evaluated:

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression | **0.5927** | 116,012 $ | **181,089 $** |
| Random Forest | 0.5663 | **113,269 $** | 186,863 $ |
| XGBoost | 0.5333 | 119,042 $ | 193,838 $ |

The most notable finding is that Linear Regression outperforms both ensemble models on R² and RMSE. This is explained by the combination of One-Hot Encoding (which made the neighbourhood effect additive and linear) and a dataset too small for ensemble models to exploit complex interactions reliably.

## Dataset

- **Name:** Montreal Canada Property Prices
- **Source:** https://www.kaggle.com/datasets/mangaljitsingh/montrealproperties
- **Origin:** Scraped from DuProprio.com — March 2022
- **Problem type:** Supervised regression — predict asking price
- **Raw size:** 924 listings × 7 columns
- **After cleaning:** ~810 listings × 26 features (including One-Hot encoded neighbourhoods)

**Note:** DuProprio is a for-sale-by-owner platform. Prices represent asking prices, not final sale prices.

## Data Cleaning Pipeline

The raw dataset required extensive cleaning before modelling. Six techniques were applied:

1. **Regex parsing of price strings** — extracted numeric values from strings like `"$849,000  Information provided by the seller"` and discarded non-parsable values like `"Price upon request"`
2. **Removal of rows with missing target** — rows where `price` could not be parsed were dropped (the target variable cannot be imputed)
3. **Parsing of remaining numeric columns** — `bedrooms`, `bathrooms` (including half-baths as 0.5), and `living area` (with ft² → m² conversion)
4. **Outlier removal** — fixed cap at $5,000,000 for price (to preserve legitimate luxury listings while removing commercial anomalies); IQR × 3 for `living_area_m2` and `bedrooms`
5. **Median imputation after the train/test split** — medians calculated on training data only, then applied to the test set, to avoid data leakage
6. **One-Hot Encoding of neighbourhood** — `region` is a nominal variable; Label Encoding would have introduced false numerical ordering for Linear Regression

## Features Used

| Feature | Description |
|---|---|
| `bedrooms` | Number of bedrooms (parsed from string) |
| `bathrooms` | Number of bathrooms, half-baths counted as 0.5 |
| `living_area_m2` | Living space in m² (converted from ft²) |
| `has_lot_info` | Binary: 1 if lot dimension listed (house/plex), 0 if not (likely condo) |
| `quartier_*` | One-Hot encoded neighbourhood columns (22 binary features) |

## Prerequisites

The notebook is written in **Python** in a **Jupyter Notebook** and uses:

- [pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [scikit-learn](https://scikit-learn.org/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [Matplotlib](https://matplotlib.org/)
- [Seaborn](https://seaborn.pydata.org/)

## Running the Notebook

### On Google Colab

Place the dataset file in your Google Drive:

```
MyDrive/AI_class/untidy_Montreal_property_listings.xlsx
```

Then open the notebook in Colab and update the file path in the loading cell if needed:

```python
df_raw = pd.read_excel('/content/drive/MyDrive/AI_class/untidy_Montreal_property_listings.xlsx')
```

Run all cells in order. No GPU required — all three models train in under a minute on CPU.

### Installing dependencies

If running locally:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn openpyxl
```
