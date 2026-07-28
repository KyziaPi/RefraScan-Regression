# src/preprocessing.py
import os
import pandas as pd
import numpy as np
import cv2
import random
import tensorflow as tf
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def load_and_clean_data(csv_path, img_dir):
    """Loads the dataset and maps filenames natively for Kaggle environment."""
    df = pd.read_csv(csv_path)
    
    def create_filename(row):
        side = "OD" if row['eye_side'] == 'right' else "OS"
        return f"RET{str(row['ID']).zfill(3)}{side}.jpg"
    
    df['full_path'] = df.apply(lambda r: os.path.join(img_dir, create_filename(r)), axis=1)
    return df

# For future testing
def apply_clahe(img):
    """Applies CLAHE enhancement in LAB color space to boost retinal contrast."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
    return enhanced

def load_and_preprocess_image(img_path, target_size=(300, 300)):
    """
    Loads image, and handles padding vs standard resize.
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at path: {img_path}")
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Calculate padding dimensions
        h, w = img.shape[:2]
        th, tw = target_size
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        
        # Resize image keeping aspect ratio
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        # Create canvas and center the image
        padded = np.zeros((th, tw, 3), dtype=np.uint8)
        top = (th - nh) // 2
        left = (tw - nw) // 2
        padded[top : top + nh, left : left + nw] = resized
        
        return padded
        
        # 1. Apply CLAHE contrast enhancement on all images
        #img = apply_clahe(img)
        
        # 2. Resize image
        #img_tensor = tf.convert_to_tensor(img, dtype=tf.float32)
        #padded_tensor = tf.image.resize_with_pad(img_tensor, target_size[0], target_size[1])
        #img = padded_tensor.numpy().astype(np.uint8)
            
        #return img
    except Exception as e:
        return np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
    
def augment_image(img, spherical_equivalent=None):
    """
    Applies a capped number of light augmentations based on the spherical equivalent:
      - SE <= -0.5 (Myopia range)        : Max 1 transformation (or none)
      - SE >=  0.5 (Hyperopia range)     : Max 2 transformations (1-2)
      - -0.5 < SE < 0.5 (Emmetropia range): Max 3 transformations (1-3)
      
    Allowed transforms (all mild):
      - Small rotation (±10° to ±15°)
      - Horizontal flip
      - Slight brightness/contrast adjustment
      - Small zoom (crop & resize)
      - Small translation (shift)
    """
    # Ensure tensor/array is converted to float32 NumPy array for processing
    img_np = np.array(img, dtype=np.float32)
    
    # 1. Determine maximum allowed transformations based on spherical_equivalent
    if spherical_equivalent is not None:
        if spherical_equivalent <= -0.5:
            max_transforms = random.choice([0, 1])
        elif spherical_equivalent >= 0.5:
            max_transforms = random.choice([1, 2])
        else:
            max_transforms = random.choice([1, 2, 3])
    else:
        max_transforms = random.choice([0, 1]) # Default fallback

    if max_transforms == 0:
        return np.clip(img_np, 0.0, 255.0).astype(np.float32)

    # 2. Define pool of mild transformation functions
    # Intensity factor scales linearly with class_weight (clamped between 0.5 and 1.5)
    intensity = 1.0
    h, w = img_np.shape[:2]

    def apply_rotation(img_arr):
        # Angle ranges between ±(8° * intensity) up to ±15° max
        angle_deg = random.uniform(-10.0, 10.0) * intensity
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
        return cv2.warpAffine(img_arr, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    def apply_flip(img_arr):
        return cv2.flip(img_arr, 1)

    def apply_brightness_contrast(img_arr):
        # Small delta scaled by class weight
        brightness_delta = random.uniform(-0.08, 0.08) * intensity * 255.0
        contrast_factor = random.uniform(
            1.0 - (0.1 * intensity), 1.0 + (0.1 * intensity)
        )
        adjusted = (
            (img_arr - 127.5) * contrast_factor + 127.5 + brightness_delta
        )
        return adjusted

    def apply_zoom(img_arr):
        # Small central crop and resize back to original dimensions (1-5% zoom)
        crop_factor = random.uniform(0.92, 0.98)
        new_h, new_w = int(h * crop_factor), int(w * crop_factor)
        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)

        cropped = img_arr[top : top + new_h, left : left + new_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    def apply_translation(img_arr):
        max_shift = max(2, int(12 * intensity))
        tx = random.randint(-max_shift, max_shift)
        ty = random.randint(-max_shift, max_shift)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(img_arr, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # 3. Randomly select exact transforms up to max_transforms cap
    transform_pool = [apply_rotation, apply_flip, apply_brightness_contrast, apply_zoom, apply_translation]
    selected_transforms = random.sample(transform_pool, min(max_transforms, len(transform_pool)))

    # 4. Sequential execution of selected capped transformations
    for transform_fn in selected_transforms:
        img_np = transform_fn(img_np)

    return np.clip(img_np, 0.0, 255.0).astype(np.float32)
    
def create_multimodal_generator(df, metadata_cols, target_col="spherical_equivalent", batch_size=16, target_size=(300, 300), augment=False, preprocess_fn=None, image_loader=None):
    """
    Generator yielding multi-modal inputs: (images, metadata) and targets.
    Handles arbitrary numeric & categorical metadata columns via One-Hot Encoding.
    """
    df_copy = df.copy().reset_index(drop=True)
    
    # Pre-process metadata columns: handle categorical string variables via One-Hot Encoding
    processed_meta = []
    for col in metadata_cols:
        if df_copy[col].dtype == 'object' or isinstance(df_copy[col].dtype, pd.CategoricalDtype):
            # One-hot encode string/categorical columns (e.g., data_origin)
            dummies = pd.get_dummies(df_copy[col], prefix=col, drop_first=False)
            processed_meta.append(dummies)
        else:
            # Numeric columns (e.g., age)
            processed_meta.append(df_copy[[col]])
            
    # Concatenate processed metadata into a single DataFrame and convert safely to float32
    metadata_df = pd.concat(processed_meta, axis=1)
    metadata_matrix = metadata_df.values.astype(np.float32)
    
    # Fallback to load_and_preprocess_image if no custom loader is passed
    loader_fn = (
        image_loader if image_loader is not None else load_and_preprocess_image
    )

    while True:
        images = []
        metadata = []
        targets = []

        if augment:
            # --- TRAINING MODE: Equal Class-Balanced Sampling ---
            indices = np.random.choice(df_copy.index, size=batch_size, replace=True)
        else:
            # --- VAL / TEST MODE: Sequential / Standard Sampling ---
            indices = np.random.choice(df_copy.index, size=batch_size, replace=False)

        for idx in indices:
            row = df_copy.iloc[idx]
            target_val = row[target_col]

            # 1. Load image
            img_path = row["full_path"]
            img = loader_fn(img_path, target_size=target_size)

            # 2. Extract label & apply balanced augmentation
            if augment:
                img = augment_image(img, spherical_equivalent=target_val)

            # 3. Preprocess image
            if preprocess_fn:
                img = preprocess_fn(img)

            images.append(img)

            # 4. Extract metadata
            metadata.append(metadata_matrix[idx])
            targets.append(target_val)

        # Convert to arrays and yield
        batch_images = np.array(images, dtype=np.float32)
        batch_meta = np.array(metadata, dtype=np.float32)
        batch_targets = np.array(targets, dtype=np.int32) if targets else None

        if batch_targets is not None:
            yield (batch_images, batch_meta), batch_targets
        else:
            yield (batch_images, batch_meta)

def scale_age_feature(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame = None,
    age_col: str = "age",
    scaler_save_path: str = "age_scaler.pkl",
):
  """Fits MinMaxScaler on train_df[age_col], transforms val_df and test_df,

  and appends an '{age_col}_scaled' column to each.
  """
  scaler = MinMaxScaler()

  # Create copies to prevent SettingWithCopy warnings
  train_df = train_df.copy()
  val_df = val_df.copy()

  # 1. Fit & transform on training data
  train_df[f"{age_col}_scaled"] = scaler.fit_transform(train_df[[age_col]])

  # 2. Transform validation data using training bounds
  val_df[f"{age_col}_scaled"] = scaler.transform(val_df[[age_col]])

  # 3. Transform test data if available
  if test_df is not None:
    test_df = test_df.copy()
    test_df[f"{age_col}_scaled"] = scaler.transform(test_df[[age_col]])

  # 4. Save fitted scaler artifact
  if scaler_save_path:
    joblib.dump(scaler, scaler_save_path)

  if test_df is not None:
    return train_df, val_df, test_df
  return train_df, val_df