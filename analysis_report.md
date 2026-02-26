# ML pipeline report

Train size: 100000
Test size: 100000
Target transform: log1p(price)
Price min/mean/max: 4680056.00/16512098.23/44403310.00

## Data cleaning
- Missing values: none in train/test.
- Clipping applied: floor <= floor_max, total_area>=1, extra_area>=0.

## Feature engineering
- Standardized numeric features, log(area), shares and age features.
- One-hot encoding for 5 categorical features.
- Interaction model adds nonlinear and cross-features.

## CV and stacking (RMSE on log-target)
- Fold 1: basic=0.02754, interactions=0.02835
- Fold 2: basic=0.02772, interactions=0.02847
- Fold 3: basic=0.02748, interactions=0.02827
- Fold 4: basic=0.02770, interactions=0.02862
- Fold 5: basic=0.02754, interactions=0.02870
- OOF basic RMSE=0.02760
- OOF interactions RMSE=0.02848
- OOF stacked RMSE=0.02705, best blend weight=0.62
