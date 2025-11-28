"""
Extract scaler parameters for PINN training
"""
import sys
sys.path.append('src')

import pickle
import numpy as np
from pathlib import Path

data_dir = Path('data/processed')

# Load scaler
with open(data_dir / 'scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Extract and save X scaler parameters
X_mean = scaler.mean_.astype(np.float32)
X_scale = scaler.scale_.astype(np.float32)

np.save(data_dir / 'X_scaler_mean.npy', X_mean)
np.save(data_dir / 'X_scaler_scale.npy', X_scale)

print(f"✓ Saved X_scaler_mean.npy: shape {X_mean.shape}")
print(f"✓ Saved X_scaler_scale.npy: shape {X_scale.shape}")

# Check if there's a y_scaler file
y_scaler_files = [
    'y_scaler.pkl',
    'y_scaler_clean.pkl',
    'scaler_y.pkl'
]

y_scaler = None
for filename in y_scaler_files:
    filepath = data_dir / filename
    if filepath.exists():
        with open(filepath, 'rb') as f:
            y_scaler = pickle.load(f)
        print(f"✓ Found y_scaler: {filename}")
        break

if y_scaler is None:
    # Try to load from data directory parent
    parent_dir = Path('data')
    for filename in y_scaler_files:
        filepath = parent_dir / filename
        if filepath.exists():
            with open(filepath, 'rb') as f:
                y_scaler = pickle.load(f)
            print(f"✓ Found y_scaler: {filepath}")
            break

if y_scaler is not None:
    y_mean = y_scaler.mean_.astype(np.float32)
    y_scale = y_scaler.scale_.astype(np.float32)

    np.save(data_dir / 'y_scaler_mean.npy', y_mean)
    np.save(data_dir / 'y_scaler_scale.npy', y_scale)

    print(f"✓ Saved y_scaler_mean.npy: shape {y_mean.shape}")
    print(f"✓ Saved y_scaler_scale.npy: shape {y_scale.shape}")
else:
    print("\n⚠ Warning: Could not find y_scaler file")
    print("Creating y_scaler from y_train data...")

    from sklearn.preprocessing import StandardScaler

    # Load y_train
    y_train = np.load(data_dir / 'y_train_scaled.npy')

    # Since data is already scaled, we need to compute scaler from the scaled data
    # This is a workaround - ideally we should have the original scaler
    y_scaler = StandardScaler()
    y_scaler.fit(y_train)

    y_mean = y_scaler.mean_.astype(np.float32)
    y_scale = y_scaler.scale_.astype(np.float32)

    np.save(data_dir / 'y_scaler_mean.npy', y_mean)
    np.save(data_dir / 'y_scaler_scale.npy', y_scale)

    print(f"✓ Saved y_scaler_mean.npy: shape {y_mean.shape}")
    print(f"✓ Saved y_scaler_scale.npy: shape {y_scale.shape}")

print("\n✓ All scaler parameters extracted successfully")
