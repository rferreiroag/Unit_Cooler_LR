"""
Create scaler parameter files for PINN from processed data
"""
import pandas as pd
import numpy as np
from pathlib import Path

# Use the no_leakage processed data
data_dir = Path('data/processed_no_leakage')

print("Loading training data...")

# Load unscaled training data
X_train_df = pd.read_csv(data_dir / 'X_train.csv')
y_train_df = pd.read_csv(data_dir / 'y_train.csv')

# Convert to numpy
X_train = X_train_df.values
y_train = y_train_df.values

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

# Calculate scaler parameters (StandardScaler formula)
# mean_ = mean of each feature
# scale_ = std of each feature

X_mean = X_train.mean(axis=0).astype(np.float32)
X_scale = X_train.std(axis=0).astype(np.float32)

y_mean = y_train.mean(axis=0).astype(np.float32)
y_scale = y_train.std(axis=0).astype(np.float32)

# Save to data/processed (where PINN script expects them)
output_dir = Path('data/processed')
output_dir.mkdir(exist_ok=True, parents=True)

np.save(output_dir / 'X_scaler_mean.npy', X_mean)
np.save(output_dir / 'X_scaler_scale.npy', X_scale)
np.save(output_dir / 'y_scaler_mean.npy', y_mean)
np.save(output_dir / 'y_scaler_scale.npy', y_scale)

print(f"\n✓ Saved X_scaler_mean.npy: shape {X_mean.shape}")
print(f"✓ Saved X_scaler_scale.npy: shape {X_scale.shape}")
print(f"✓ Saved y_scaler_mean.npy: shape {y_mean.shape}")
print(f"✓ Saved y_scaler_scale.npy: shape {y_scale.shape}")

# Verify by checking a sample transformation
print("\nVerifying scaler parameters...")
X_scaled_manual = (X_train[0] - X_mean) / X_scale

# Load the actual scaled data
X_train_scaled = np.load(data_dir / 'X_train_scaled.npy')
X_scaled_actual = X_train_scaled[0]

# Compare
diff = np.abs(X_scaled_manual - X_scaled_actual).max()
print(f"Max difference between manual and actual scaling: {diff:.6f}")

if diff < 1e-3:
    print("✓ Scaler parameters are correct!")
else:
    print("⚠ Warning: Scaler parameters may not match exactly")

print("\n✓ All scaler parameters created successfully")
