"""
Script di controllo per l'esperimento sulle situazioni inedite.
Esegue in sequenza stima, addestramento e valutazione per tutte le combinazioni
"""
import os
import sys
import subprocess

# Le quattro configurazioni piu' povere
SPLITS = [(30, 70), (20, 80), (10,90), (5,95)] 

# Tre semi diversi
SEEDS = [42, 1, 7]

# Le due situazioni inedite generate 
SITUATIONS = ['long_commands', 'coupled_actuators']

# Percentuale di validazione
VALIDATION_SHARE = 0.15

MODEL_DRIVEN = ['model_driven_approx.py', 'evaluate_model_driven.py']
NETWORKS = ['train.py', 'evaluate_data_driven.py',
            'train_pinn.py', 'evaluate_pinn.py']

for situation in SITUATIONS:
    for train_percent, test_percent in SPLITS:
        tag = f'{train_percent}_{test_percent}'

        total = train_percent / 100
        val_frac = total * VALIDATION_SHARE
        train_frac = total - val_frac

        for index, seed in enumerate(SEEDS):
            env = {**os.environ,
                'DATASET_NAME': f'dataset_{situation}.csv',
                'SITUATIONS_SPLIT': '1',
                'SPLIT_TAG': tag,
                'TRAIN_FRAC': str(train_frac),
                'VAL_FRAC': str(val_frac),
                'SEED': str(seed),
                'PHYSICS_MODEL': 'approx',
                'LAMBDA_PHYSICS': '1.0',
                'RESULTS_FILE': f'results_situations/{situation}.csv',
                'FIGURES_DIR': f'figures_situations/{situation}'}

            scripts = (MODEL_DRIVEN + NETWORKS) if index == 0 else NETWORKS

            for script in scripts:
                print(f'{situation} {tag} seed {seed}: {script}', flush = True)
                subprocess.run([sys.executable, script], env = env, cwd = 'src', check = True)
                