"""Check the structure of the pickled model"""
import pickle
from pathlib import Path

model_path = Path('models/lightgbm_model_no_leakage.pkl')

with open(model_path, 'rb') as f:
    data = pickle.load(f)

print(f"Type: {type(data)}")
print(f"\nKeys (if dict): {data.keys() if isinstance(data, dict) else 'Not a dict'}")

if isinstance(data, dict):
    for key, value in data.items():
        print(f"\n{key}: {type(value)}")
        if hasattr(value, 'predict'):
            print(f"  -> Has predict method!")
