"""
Standalone script to regenerate all synthetic datasets.
Run from the project root: python data/generate_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generator import DataGenerator

if __name__ == "__main__":
    gen = DataGenerator(seed=42)
    datasets = gen.generate_all(output_dir="data")
    print("\nDataset summary:")
    for name, df in datasets.items():
        print(f"  {name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
