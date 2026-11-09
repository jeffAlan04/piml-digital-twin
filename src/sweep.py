import os, sys, subprocess

SPLITS = [(0.70, 0.15), (0.50, 0.20), (0.35, 0.15), (0.20, 0.05), (0.10, 0.05)]

SCRIPTS = ['train.py', 'model_driven_exact.py', 'model_driven_approx.py', 'evaluate_data_driven.py', 'evaluate_model_driven.py']

for train_frac, val_frac in SPLITS:
    test_frac = round(1 - train_frac - val_frac, 2)
    tag = f'{int(train_frac * 100)}_{int(val_frac * 100)}_{int(test_frac * 100)}'

    env = {**os.environ,
           'TRAIN_FRAC': str(train_frac),
           'VAL_FRAC': str(val_frac),
           'SPLIT_TAG': tag,
           'SEED': '42'}

    for script in SCRIPTS:
        print(f'{tag}: {script}', flush = True)
        subprocess.run([sys.executable, script], env = env, cwd = 'src', check = True)