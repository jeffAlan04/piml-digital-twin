import os
import csv
from config import SRC_DIR

RESULTS_PATH = os.path.join(SRC_DIR, os.environ.get('RESULTS_FILE', 'results.csv'))
os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok = True)
def save_row(tag, seed, model_name, mse, mae, rmse, r2, n_samples):
    row = {'tag': tag, 'seed': seed, 'model': model_name, 'mse': mse, 'mae': mae, 'rmse': rmse, 'r2': r2, 'test_samples': n_samples}

    new_file = not os.path.exists(RESULTS_PATH)

    with open(RESULTS_PATH, 'a', newline = '') as f:
        writer = csv.DictWriter(f, fieldnames = row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)
