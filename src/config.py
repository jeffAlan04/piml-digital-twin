"""
Configurazione dello split
"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, 'data')
FIGURES_DIR = os.environ.get('FIGURES_DIR', 'figures')

N_SAMPLES = 4801

TRAIN_FRAC = float(os.environ.get('TRAIN_FRAC', 0.70)) # Frazione di training
VAL_FRAC = float(os.environ.get('VAL_FRAC', 0.15)) # Frazione di validazione

TAG = os.environ.get('SPLIT_TAG', '70_30')
SEED = int(os.environ.get('SEED', 1))

IS_REFERENCE = (TAG == '70_30')

DATASET_PATH = os.path.join(DATA_DIR, 'dataset.csv')

PREFIX = TAG 

LAMBDA_PHYSICS = float(os.environ.get('LAMBDA_PHYSICS', 1.0))
PHYSICS_MODEL = os.environ.get('PHYSICS_MODEL', 'approx')
PINN_RUN = f'{PREFIX}_{PHYSICS_MODEL}_lambda{LAMBDA_PHYSICS:g}_s{SEED}'

def switch_sample(n_samples):
    return int(n_samples * TRAIN_FRAC) + int(n_samples * VAL_FRAC)

