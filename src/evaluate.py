import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

def evaluate_model(
    model,
    test_ds,
    steps=None,
    y_true=None,
    target_col="spherical_equivalent"
):
    """Evaluates continuous regression performance using MAE and R^2 Score."""
    print("\n--- Running Regression Inference ---")

    # 1. Run predictions
    y_pred = model.predict(test_ds, steps=steps).flatten()

    # 2. Extract ground truth safely
    if y_true is None:
        if hasattr(test_ds, "df") and target_col in test_ds.df:
            y_true = test_ds.df[target_col].values
        else:
            y_true_list = []
            for idx, batch in enumerate(test_ds):
                if steps is not None and idx >= steps:
                    break
                y_true_list.extend(batch[1])
            y_true = np.array(y_true_list)

    # 3. Align lengths FIRST
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    # 4. Print Sample Predictions
    print("\n--- Sample Predictions vs Ground Truth (First 10) ---")
    print(f"{'Actual SE':<15} | {'Predicted SE':<15} | {'Absolute Error':<15}")
    print("-" * 50)

    for i in range(min(10, min_len)):
        err = abs(y_true[i] - y_pred[i])
        print(f"{y_true[i]:<15.4f} | {y_pred[i]:<15.4f} | {err:<15.4f}")

    # 5. Calculate Regression Metrics
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- Evaluation Metrics ---")
    print(f"Mean Absolute Error (MAE) : {mae:.4f}")
    print(f"R² Score                  : {r2:.4f}")

    return {
        "mae": mae,
        "r2": r2,
    }