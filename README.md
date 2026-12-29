# Used_Car_Price_Prediction_Using_Random_Forest_Regressor_TMP
Used car price prediction for the Indian market using a Random Forest Regressor on 15,411 CarDekho listings. Covers data checks, feature engineering, target encoding, model comparison, hyperparameter search, SHAP explainability and a price prediction pipeline. The final model achieves a test R² of 0.946. Built with Python and scikit-learn.
# Used Car Price Prediction using Random Forest

A supervised regression project that estimates the fair selling price of a used car in India from its specifications, usage history and market attributes.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Project Workflow](#project-workflow)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Cleaning and Feature Engineering](#data-cleaning-and-feature-engineering)
7. [Data Preprocessing](#data-preprocessing)
8. [Model Development](#model-development)
9. [Model Explainability](#model-explainability)
10. [Price Prediction Pipeline](#price-prediction-pipeline)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Limitations and Next Steps](#limitations-and-next-steps)

## Problem Statement

The used car market in India is dynamic, fragmented and decentralized. Prices vary widely with factors such as brand, age, engine capacity, fuel efficiency and market conditions. Individual sellers and small dealerships lack a standardized, data-driven benchmark. Overpricing leads to long listing times and lost sales, while underpricing causes direct financial loss.

The objective is to build an end-to-end machine learning model that estimates the selling price of a used car. A Random Forest Regressor is used to capture non-linear relationships and interactions between features.

## Dataset

The data is in `cardekho_imputated.csv`, with 15,411 listings. It covers 32 brands and 120 models and has no missing values.

| Feature | Description |
| --- | --- |
| `car_name` | Full name of the car |
| `brand` | Brand of the car |
| `model` | Model of the car |
| `vehicle_age` | Years since the car was bought |
| `km_driven` | Distance driven in kilometers |
| `seller_type` | Dealer, Individual or Trustmark Dealer |
| `fuel_type` | Petrol, Diesel, CNG, LPG or Electric |
| `transmission_type` | Manual or Automatic |
| `mileage` | Kilometers per litre |
| `engine` | Engine capacity in cc |
| `max_power` | Maximum power in BHP |
| `seats` | Number of seats |
| `selling_price` | Listed sale price in rupees (target) |

The file also contains an `Unnamed: 0` index column, which is removed before modeling.

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy
- Visualization: Matplotlib, Seaborn, pydotplus
- Modeling, preprocessing and tuning: scikit-learn
- Explainability: SHAP
- Model saving: joblib

## Project Workflow

1. Import the libraries and dataset.
2. Check for duplicates and invalid values.
3. Create new features and explore the data.
4. Split, encode and scale the data.
5. Compare regression models.
6. Tune and train the Random Forest model.
7. Explain the model.
8. Predict prices for sample cars.

## Exploratory Data Analysis

| Aspect | Observation |
| --- | --- |
| Selling price | Heavily right-skewed; median ₹5,56,000, with a few cars near ₹4 crore |
| Vehicle age | Median of 6 years |
| Kilometers driven | Median of 50,000 km |
| Fuel type | Petrol and Diesel dominate |
| Transmission | About 79% of cars are manual |
| Brands | Maruti and Hyundai have the most listings |

## Data Cleaning and Feature Engineering

- Duplicate rows are checked.
- Two rows with invalid seat counts are removed, leaving 15,409 listings.
- Selling price, kilometers driven and vehicle age are checked for invalid values; none are found.

Four features are created:

| Feature | Definition |
| --- | --- |
| `age_x_log_km` | Vehicle age multiplied by the log of kilometers driven |
| `power_to_engine` | Maximum power divided by engine capacity |
| `power_per_seat` | Maximum power divided by number of seats |
| `mileage_x_engine` | Mileage multiplied by engine capacity |

## Data Preprocessing

1. `car_name` and the index column are dropped.
2. The data is split 80:20 into training (12,327 rows) and test (3,082 rows) sets.
3. `brand` and `model` are target encoded using mean prices from the training data only.
4. `seller_type`, `fuel_type` and `transmission_type` are one-hot encoded.
5. Numerical features are standardized with `StandardScaler`, fitted on the training data.

The final data has 19 features.

## Model Development

### Evaluation metrics

| Metric | Meaning |
| --- | --- |
| RMSE | Penalizes large pricing errors more heavily |
| MAE | Average pricing error in rupees |
| R² | Share of price variation explained by the model |

### Model comparison (default settings)

| Model | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
| --- | --- | --- | --- | --- |
| Random Forest | 0.983 | 0.932 | 2,04,980 | 90,444 |
| Decision Tree | 0.999 | 0.903 | 2,43,495 | 1,14,759 |
| K-Neighbors | 0.898 | 0.866 | 2,86,816 | 1,05,977 |
| Ridge | 0.841 | 0.755 | 3,87,895 | 1,86,795 |
| Linear Regression | 0.841 | 0.755 | 3,87,907 | 1,86,845 |
| Lasso | 0.841 | 0.755 | 3,87,913 | 1,86,853 |

Random Forest has the highest test R² and the lowest test RMSE. The Decision Tree shows clear overfitting.

### Hyperparameter search

Randomized Search tries 50 combinations with 5-fold cross-validation, scored by R². The best combination found has 200 trees, a maximum depth of 15 and 8 features per split, with a cross-validation R² of 0.891.

### Final model

The final model uses the following settings, which differ slightly from the best combination found by the search.

| Parameter | Value |
| --- | --- |
| `n_estimators` | 500 |
| `max_depth` | 15 |
| `max_features` | 7 |
| `min_samples_split` | 2 |

| Result | Training | Test |
| --- | --- | --- |
| R² | 0.982 | 0.946 |
| RMSE (₹) | 1,23,801 | 1,81,684 |

A single tree from the forest is also plotted to show how the model splits the data.

## Model Explainability

Feature importance from the model:

| Feature | Approximate importance |
| --- | --- |
| `model_encoded` | 0.31 |
| `max_power` | 0.20 |
| `brand_encoded` | 0.12 |
| `age_x_log_km` | 0.08 |

SHAP analysis on up to 1,000 test cars shows the direction of these effects:

- Premium models and higher power raise the predicted price.
- Older cars, and greater combined age and distance driven, lower it.
- Higher-value brands and larger engines push the price up.

SHAP heatmap and waterfall plots are used to explain individual predictions.

## Price Prediction Pipeline

The model, scaler, encoding maps and column list are saved with joblib. The function `predict_car_price` applies the same preprocessing to a new car and returns its estimated price.

| Input | Value |
| --- | --- |
| Brand and model | Maruti Swift |
| Age and distance | 5 years, 50,000 km |
| Fuel and transmission | Petrol, Manual |
| Engine, power, mileage | 1197 cc, 81.8 BHP, 20 kmpl |
| Seller and seats | Individual, 5 |
| Predicted price | ₹4,42,658 |

## Key Insights and Outcome

Outcome: a price estimation model with a test R² of 0.946 and a reusable prediction pipeline.

Insights:

- The car's model is the strongest price driver, followed by engine power and brand.
- The engineered age and distance feature is more influential than either raw value.
- Random Forest performs much better than the linear models, which indicates non-linear pricing patterns.

## Limitations and Next Steps

Limitations:

- Training performance is higher than test performance, so there is some overfitting.
- Prices are listed prices and may differ from final sale prices.
- The data does not include car condition, location or service history.
- The prediction function does not handle brands or models absent from the training data.

Next steps:

- Validate the final settings with cross-validation.
- Check the results with permutation importance.
- Handle unseen brands and models in the prediction function.
