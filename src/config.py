"""
Configurazione dello split
"""
import os

TRAIN_FRAC = float(os.environ.get('TRAIN_FRAC', 0.70)) # Frazione di training
VAL_FRAC = float(os.environ.get('VAL_FRAC', 0.15)) # Frazione dei validazione

# Identifica la suddivisione
TAG = os.environ.get('SPLIT_TAG', '70_15_15')

IS_REFERENCE = (TAG == '70_15_15')

# Seme dell'addestramento
SEED = int(os.environ.get('SEED', 42))

RUN = f'{TAG}_s{SEED}'