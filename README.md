# U.S. Grid Interconnection Queue Completion Predictor

A 5-fold cross-validated least-squares classification model that evaluates whether entry-time transmission queue attributes can predict commercial operation vs. withdrawal across **23,855** resolved U.S. power projects from the Lawrence Berkeley National Laboratory (LBNL) *Queued Up* dataset (excluding NYISO).

## Key Results
* **Held-Out Accuracy:** 84.07% (vs. 83.29% naive baseline)
* **Completion Precision:** 64.23% (**3.84× lift** over the 16.71% historical completion rate)
* **Withdrawal Specificity:** 98.82%
* **Operational Recall:** 10.59% (422 / 3,986 completed projects)

The model functions as a high-precision screening filter rather than a complete predictor, indicating that post-entry factors (network upgrade costs, permitting) drive most queue outcomes.

## Methodology
* **Features (21-column design matrix):** Proposed capacity (`total_mw`), engineered square-root capacity (`sqrt_mw`) for sublinear size penalties, planned timeline (`est_length`), 7 ISO/region indicators (ref: CAISO), and 10 resource-type indicators (ref: Battery).
* **Validation:** 5-fold shuffled cross-validation (`random_state=42`) with Gram-Schmidt orthogonalization confirming full linear independence across all 21 columns on every fold.

## Visual Diagnostics
![Completion Rate by Region](figures/fig1_data_pattern.png)
![Model Comparison](figures/fig2_model_comparison.png)
![Error Rate by Resource Type](figures/fig3_error_diagnostic.png)

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt# us-interconnection-queue-predictor
