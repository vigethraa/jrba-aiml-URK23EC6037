# Bug Fix Report

## Malligai Fibernet - ML Utility Functions

| # | Function | What goes wrong | Cause in code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels() | Got a KeyError when converting Yes to 1. | The dictionary contained lowercase yes, but Python is case-sensitive. | Used strip() and lower() to remove extra spaces and convert uppercase to lowercase. | The unit test failed before the correction and passed after fixing the code. |
| 2 | split_and_scale() | Data leakage occurred during scaling. | The scaler was fitted before splitting the data. | Fitted the scaler only on the training data. | Verified that the training mean became approximately zero and the test passed. |
| 3 | apply_threshold() | Probability of 0.5 returned 0 instead of 1. | Used > instead of >=. | Changed the comparison to >=. | The threshold test passed. |
| 4 | confusion_counts() | FP and FN counts were incorrect. | The counters were swapped. | Corrected the FP and FN counters. | The calculated counts matched the expected counts. |
| 5 | precision_recall() | ZeroDivisionError occurred. | There was no denominator check. | Returned 0.0 when the denominator was zero. | The zero-division test passed. |
| 6 | f1() | Incorrect F1-score of 0.625 instead of 0.6. | Used arithmetic mean instead of harmonic mean. | Corrected the formula using harmonic mean. | The F1-score test passed. |
