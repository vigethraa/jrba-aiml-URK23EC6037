# Model Card - Malligai Fibernet Churn Prediction

## 1. What the model does

My model predicts whether Malligai Fibernet customers are likely
to leave the broadband service. This system helps identify
customers who need retention support.

I selected Balanced Logistic Regression because it identifies
more customers who are likely to churn compared to ordinary
Logistic Regression.

## 2. Data

| Parameter | Actual result |
|---|---:|
| Original records | 621 |
| Cleaned records | 600 |
| Training records | 450 |
| Testing records | 150 |
| Input features | 8 |
| Churned customers | 158 |
| Overall churn rate | 26.3% |
| Missing internet speed values | 31 |

Missing numerical values are handled using median imputation.
Preprocessing is fitted only on the training data to prevent
data leakage.

## 3. Results table

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage experiment | 0.993 | 1.000 | 0.975 | 0.987 |

Balanced Logistic Regression identified 24 out of 40 churned
customers, while ordinary Logistic Regression identified only 15.

The leakage experiment is not suitable for real-world use because
it includes information available after customer churn.

The five-fold cross-validation F1-score for Balanced Logistic
Regression was 0.527 with a standard deviation of 0.055.

## 4. Fairness check

| Parameter | Rural | Urban |
|---|---:|---:|
| Customers tested | 68 | 82 |
| Actual churn rate | 26.5% | 26.8% |
| Predicted churn rate | 36.8% | 37.8% |
| Recall | 50.0% | 68.2% |

The model identifies urban churned customers better than rural
churned customers. The recall difference is 18.2 percentage
points. This difference needs further investigation and improvement.

## 5. Limitations and safe use

The dataset contains only 600 cleaned customer records.
The model may produce incorrect predictions, and its performance
differs between rural and urban customers.

Customer information must be protected. Predictions should support
human decisions rather than automatically penalize customers.

Collecting more data and performing further testing could improve
the reliability and fairness of the model.
