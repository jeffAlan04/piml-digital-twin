"""
Configurazione dello split
"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, 'data')
FIGURES_DIR = os.environ.get('FIGURES_DIR', 'figures')

# Suddivisione dell'esperimento sulle situazioni
SITUATIONS_SPLIT = os.environ.get('SITUATIONS_SPLIT') == '1'

TRAIN_FRAC = float(os.environ.get('TRAIN_FRAC', 0.70)) # Frazione di training
VAL_FRAC = float(os.environ.get('VAL_FRAC', 0.15)) # Frazione di validazione

# Etichetta della configurazione e seme per la riproducibilita'
TAG = os.environ.get('SPLIT_TAG', '70_30')
SEED = int(os.environ.get('SEED', 1))

# Nome e percorso completo del file CSV nel dataset
DATASET_NAME = os.environ.get('DATASET_NAME', 'dataset.csv')
DATASET_PATH = os.path.join(DATA_DIR, DATASET_NAME)

DATASET_TAG = os.path.splitext(DATASET_NAME)[0].replace('dataset', '').strip('_')

# Prefissi univoci per evitare sovrascritture tra configurazioni e semi diversi
PREFIX = f'{DATASET_TAG}_{TAG}' if DATASET_TAG else TAG # Usate per il model-driven
RUN = f'{PREFIX}_s{SEED}' # Usate per le reti neurali che dipendono dal seme

SERIES_DIR = os.environ.get('SERIES_DIR', os.path.join(SRC_DIR, 'series'))

# Identifica la configurazione di riferimento principale
IS_REFERENCE = (TAG == '70_30' and not DATASET_TAG)

# Iperparametri del physics-informed
LAMBDA_PHYSICS = float(os.environ.get('LAMBDA_PHYSICS', 1.0))
PHYSICS_MODEL = os.environ.get('PHYSICS_MODEL', 'approx')
PINN_RUN = f'{PREFIX}_{PHYSICS_MODEL}_lambda{LAMBDA_PHYSICS:g}_s{SEED}'

# Restituisce l'indice del capione in cui termine la porzione di addestramento e comincia quella di test
def switch_sample(n_samples):
    return int(n_samples * TRAIN_FRAC) + int(n_samples * VAL_FRAC)

