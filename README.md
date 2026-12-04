# Crop Yield Prediction with Artificial Neural Networks

**Student:** Kunapuli Bala Sri Sarvani

This project builds three small neural networks (MLPs) on the Agricultural Intelligence dataset:
1. **Yield regression**: predicts tonnes per hectare
2. **Low-yield risk**: a binary yes/no classifier
3. **Productivity class**: a multiclass classifier (Low / Moderate / High)

## Files

| File | What it is |
|---|---|
| `Crop_Yield_ANN.ipynb` | The executed notebook covering all six hours: EDA and cleaning, neuron/perceptron/backpropagation, the three ANN models, experiments, scenarios, debugging and saving |
| `Agricultural_Intelligence_ANN.csv` | The original dataset |
| `Agricultural_Intelligence_cleaned.csv` | The cleaned dataset (no duplicates or missing values, fixed categories and impossible values) |
| `experiment_tracker.csv` | One row per experiment: configuration, validation RMSE, losses, training time and interpretation |
| `models/yield_regression.keras` | Final regression model |
| `models/low_yield_risk.keras` | Low-yield risk classifier (class-weighted) |
| `models/productivity_classifier.keras` | Productivity classifier |
| `models/preprocessing_pipeline.joblib` | Fitted preprocessing pipeline, risk threshold, per-crop label cut-offs and class names |

## How to run

1. Install the libraries:
   ```
   pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib
   ```
2. Keep `Agricultural_Intelligence_ANN.csv` in the same folder as the notebook.
3. Open `Crop_Yield_ANN.ipynb` in Jupyter or Colab and click **Run All**. It takes about 2 minutes on a normal CPU.

Random seeds are fixed. Results can still change slightly with a different TensorFlow version.

## Data cleaning

- Removed **100 duplicate rows** (6,600 → 6,500).
- Fixed category names with extra spaces and small letters (8 → 4 regions, 10 → 5 crops).
- Replaced **72 impossible values** with missing values: pH 15, rainfall −50, temperature 75 °C, humidity 140%, soil moisture −10%, fertiliser 1,800 kg/ha.
- Split by year: 2020–2023 train, 2024 validation, 2025 test.
- Filled missing values with the **training mean** for number columns (they are roughly symmetric) and the **training mode** for category columns.
- Labels were made per crop from training percentiles: risk = below the 15th percentile; Low / Moderate / High = below the 25th / between / above the 75th percentile.
- Dropped Record_ID, Farm_ID, Year and Random_Sensor_Value (correlation 0.00 with yield) from the inputs.

## Main results (2025 test set)

| Model | Result |
|---|---|
| Yield regression (ANN) | RMSE 0.748, MAE 0.597, R² 0.780 |
| Linear Regression baseline | RMSE 0.899, R² 0.683 |
| Low-yield risk (class-weighted, threshold 0.5) | Recall 0.728, precision 0.431, F1 0.541, PR-AUC 0.597 |
| Productivity classifier | Macro F1 0.632 |

## Key findings

- Crop type, previous yield (r = 0.60) and heat-stress days (r = −0.22) are the strongest drivers of yield.
- The ANN beats Linear Regression because it can learn non-linear effects.
- Class weighting doubled recall for risky farms (0.34 → 0.73). Accuracy is misleading here, because always predicting "no risk" already scores 85%.
- In the experiments, zeros initialisation and unscaled inputs failed badly, and sigmoid and SGD learned slowly. Learning rate 0.1 was fastest but killed 12% of the ReLU neurons. I measured vanishing gradients in a deep sigmoid network (first-layer gradient about 40,000× smaller than the last layer's).
- Scenarios: heat stress lowered predicted yield the most (−1.26 t/ha) and triggered the risk flag. Drought and pests also lowered yield. Moderate fertiliser (150 kg/ha) gave the highest prediction.

## Limitations

- The data is synthetic. The models show associations, not causes, and the scenarios are not farming advice.
- The same farms appear in the training and test years. Performance on brand-new farms was not tested.
- Each experiment used one seed. The classifiers use the baseline architecture only.
- Optional extensions (Glorot initialisation, gradient clipping, batch normalisation, noise robustness) were not done.
