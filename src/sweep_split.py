"""
Script di controllo per l'esperimento principale.
Esegue in sequenza stima, addestramento e valutazione per tutte le combinazioni
"""

import os, sys, subprocess

# Sei configurazioni
SPLITS = [(70, 30), (50, 50), (30, 70), (20, 80), (10, 90), (5, 95)]

# 3 semi diversi
SEEDS = [42, 1, 7]

# Percentuale di validazione
VALIDATION_SHARE = 0.15

# Il model-driven non dipende dal seed: si esegue una volta sola
MODEL_DRIVEN = ['model_driven_approx.py', 'evaluate_model_driven.py']
NETWORKS = ['train.py', 'evaluate_data_driven.py',
            'train_pinn.py', 'evaluate_pinn.py']

for train_percent, test_percent in SPLITS:
    tag = f'{train_percent}_{test_percent}'

    total = train_percent / 100
    val_frac = total * VALIDATION_SHARE
    train_frac = total - val_frac

    for index, seed in enumerate(SEEDS):
        env = {**os.environ,
               'SPLIT_TAG': tag,
               'TRAIN_FRAC': str(train_frac),
               'VAL_FRAC': str(val_frac),
               'SEED': str(seed),
               'PHYSICS_MODEL': 'approx',
               'LAMBDA_PHYSICS': '1.0',
               'RESULTS_FILE': 'results_seeds/results.csv',
               'FIGURES_DIR': 'figures_seeds'}

        scripts = (MODEL_DRIVEN + NETWORKS) if index == 0 else NETWORKS

        for script in scripts:
            print(f'{tag} seed {seed}: {script}', flush = True)
            subprocess.run([sys.executable, script], env = env, cwd = 'src', check = True)