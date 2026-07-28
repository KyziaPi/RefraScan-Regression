import numpy as np
import pandas as pd
import math
from sklearn.model_selection import GroupKFold, train_test_split

from src.preprocessing import (
    create_multimodal_generator,
    load_and_preprocess_image,
    scale_age_feature,
)
from src.models import build_model
from src.train import train_model
from src.evaluate import evaluate_model

def split_holdout_test(
    df: pd.DataFrame,
    patient_col: str = "ID",
    test_size: float = 0.15,
    random_state: int = 42,
):
  """Splits dataframe into 85% CV pool and 15% Holdout Test Set strictly by patient ID."""
  df = df.copy()

  unique_ids = df[patient_col].unique()

  train_cv_ids, test_ids = train_test_split(
      unique_ids,
      test_size=test_size,
      random_state=random_state,
  )

  cv_df = df[df[patient_col].isin(train_cv_ids)].copy().reset_index(drop=True)
  test_df = df[df[patient_col].isin(test_ids)].copy().reset_index(drop=True)

  print(
      f"Dataset Split: {len(cv_df)} samples for 10-Fold CV | {len(test_df)}"
      f" samples in Holdout Test Set ({test_size * 100:.0f}%)"
  )
  return cv_df, test_df

def run_cross_validation(
    df: pd.DataFrame,
    model_name: str = "efficientnet",
    preprocess_input: callable = None,
    patient_col: str = "ID",
    target_col: str = "spherical_equivalent",
    n_splits: int = 10,
    batch_size: int = 16,
    epochs: int = 30,
    learning_rate: float = 0.0001,
    holdout_test_size: float = 0.15,
):
    """Executes 10-Fold CV for spherical equivalent regression with an isolated Holdout Test Set."""
    
    # 1. First, isolate 15% Holdout Test Set by Patient ID (No patient overlap)
    cv_df, holdout_test_df = split_holdout_test(
        df,
        patient_col=patient_col,
        test_size=holdout_test_size,
    )
    
    gkf = GroupKFold(n_splits=n_splits)
    
    # Tracking metrics
    val_metrics = {"mae": [], "r2": []}
    test_metrics = {"mae": [], "r2": []}

    print(f"\n{'='*65}")
    print(f"STARTING {n_splits}-FOLD CROSS VALIDATION (REGRESSION)")
    print(f"{'='*65}\n")

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(cv_df, y=cv_df[target_col], groups=cv_df[patient_col])
    ):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")

        # 1. Split data for the current fold
        train_df = cv_df.iloc[train_idx].copy()
        val_df = cv_df.iloc[val_idx].copy()

        # 2. Prevent Data Leakage: Scale age strictly using the fold's training set
        train_df, val_df, current_test_df = scale_age_feature(
            train_df=train_df,
            val_df=val_df,
            test_df=holdout_test_df.copy(),
            age_col="age",
            scaler_save_path=f"scaler_fold_{fold + 1}.pkl"
        )
        
        metadata_cols = ["age_scaled"]

        # 3. Create Multimodal Generators
        train_gen = create_multimodal_generator(
            train_df, 
            metadata_cols, 
            target_col=target_col,
            batch_size=batch_size, 
            augment=True, 
            preprocess_fn=preprocess_input,
            image_loader=load_and_preprocess_image
        )
        val_gen = create_multimodal_generator(
            val_df, 
            metadata_cols,
            target_col=target_col,
            batch_size=batch_size, 
            augment=False, 
            preprocess_fn=preprocess_input,
            image_loader=load_and_preprocess_image
        )
        test_gen = create_multimodal_generator(
            current_test_df,
            metadata_cols,
            target_col=target_col,
            batch_size=batch_size,
            augment=False,
            preprocess_fn=preprocess_input,
            image_loader=load_and_preprocess_image
        )
        
        # Calculate steps per epoch 
        steps_per_epoch = math.ceil(len(train_df) / batch_size)
        validation_steps = math.ceil(len(val_df) / batch_size)
        test_steps = math.ceil(len(current_test_df) / batch_size)

        # 4. Build a fresh model for each fold
        model = build_model(
            model_name=model_name,
            input_image_shape=(300, 300, 3), 
            num_metadata_features=len(metadata_cols), 
            dropout_rate=0.4
        )

        fold_model_path = f"best_{model_name}_fold_{fold + 1}.h5"
        

        # 5. Train the model
        train_model(
            model=model,
            train_ds=train_gen,
            val_ds=val_gen,
            epochs=epochs,
            learning_rate=learning_rate,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            save_path=fold_model_path,
        )

        # 6. Evaluate the best model on the fold's validation set
        model.load_weights(fold_model_path)
        print("\n[Validation Set Evaluation]")
        v_res = evaluate_model(
            model=model,
            test_ds=val_gen,
            steps=validation_steps,
            y_true=val_df[target_col].values,
        )
        
        # 7. Evaluate on Holdout Test Set
        print("\n[Holdout Test Set Evaluation]")
        t_res = evaluate_model(
            model=model,
            test_ds=test_gen,
            steps=test_steps,
            y_true=current_test_df[target_col].values,
        )

        # 8. Store results
        for m in ["mae", "r2"]:
            val_metrics[m].append(v_res.get(m, 0))
            test_metrics[m].append(t_res.get(m, 0))

    # 9. Calculate and display final average metrics
    print("\n" + "=" * 65)
    print(f"    FINAL REGRESSION SUMMARY ({n_splits}-FOLD AVERAGE)")
    print("=" * 65)

    print("\n--- Validation Performance ---")
    print(f"MAE : {np.mean(val_metrics['mae']):.4f} ± {np.std(val_metrics['mae']):.4f}")
    print(f"R²  : {np.mean(val_metrics['r2']):.4f} ± {np.std(val_metrics['r2']):.4f}")

    print("\n--- Holdout Test Performance ---")
    print(f"MAE : {np.mean(test_metrics['mae']):.4f} ± {np.std(test_metrics['mae']):.4f}")
    print(f"R²  : {np.mean(test_metrics['r2']):.4f} ± {np.std(test_metrics['r2']):.4f}")
    print("=" * 65)

    return {"val_metrics": val_metrics, "test_metrics": test_metrics}