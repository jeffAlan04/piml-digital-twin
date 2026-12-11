"""
Genera il dataset per l'esperimento con situazioni inedite
"""
import os
import numpy as np
import pandas as pd
from config import DATA_DIR
from generate_dataset import DURATION as REFERENCE_DURATION
from generate_dataset import DT, run_simulation, sample_on_grid

# Durata raddoppiata rispetto all'esperimento base
DURATION = 2 * REFERENCE_DURATION

# Meta' esatta della singola simulazione
BOUNDARY = DURATION // 2

# Configurazioni
TRAINING_PERCENTAGES = [30, 20, 10, 5]

# Intervalli di durata dei comandi per lo situazione 'long_commands'
SHORT_COMMAND = (30, 60)
LONG_COMMAND = (120, 180)

SITUATIONS = ['long_commands', 'coupled_actuators']

# Attuatori accesi insieme nella prima meta', uno alla volta nella seconda
def draw_coupled(rng, first_half):
    if first_half:
        if rng.choice([0, 1]) == 0:
            return 0, 0 # Entrambi spenti
        
        return 1, int(rng.integers(1, 10)) # Entrambi accesi

    if rng.choice([0, 1]) == 0:
        return 1, 0 # Solo il riscaldatore

    return 0, int(rng.integers(1, 10)) # Solo il raffreddatore

# Restituisce la coppia di attuatori in base alla situazione e alla meta' presa in considerazione della simulazione
def draw_commands(rng, situation, first_half):
    if situation == 'coupled_actuators':
        return draw_coupled(rng, first_half)

    return int(rng.choice([0, 1])), int(rng.integers(0, 10)) # long_commands: comandi estratti in modo indipendente

# Comandi brevi nella prima meta', lunghi nella seconda
def draw_interval(rng, situation, first_half):
    if situation == 'long_commands':
        low, high = SHORT_COMMAND if first_half else LONG_COMMAND

    else:
        low, high = 30, 180

    return int(rng.integers(low, high + 1))

# Comandi di una meta' della simulazione. L'istante iniziale e' sempre un comando nuovo
def half_actions(rng, situation, start, end, first_half, dt):
    actions = [(start, *draw_commands(rng, situation, first_half))]
    t = start

    while True:
        t += draw_interval(rng, situation, first_half) * dt

        if t >= end:
            return actions

        actions.append((t, *draw_commands(rng, situation, first_half)))

# Combina le sequenze di comandi delle due meta' della simulazione
def generate_actions(duration, situation, dt = DT, rng = None):
    rng = rng if rng is not None else np.random.default_rng()
    boundary = duration // 2

    first = half_actions(rng, situation, 0, boundary, True, dt)
    second = half_actions(rng, situation, boundary, duration, False, dt)

    return first + second

def build(situation, n_simulations = 30, sigma = 0.1, seed = 42):
    rng = np.random.default_rng(seed)
    frames = []

    for simulation_id in range(n_simulations):
        T_A_initial = rng.uniform(0, 30)
        T_B_initial = rng.uniform(0, 30)

        actions = generate_actions(DURATION, situation, DT, rng)
        solution = run_simulation(actions, DURATION, T_A_initial, T_B_initial, DT)
        frame = sample_on_grid(solution, actions, DURATION, DT, sigma, rng)

        frame.insert(0, 'simulation_id', simulation_id)
        frames.append(frame)

    return pd.concat(frames, ignore_index = True)


def stale(dataset):
    return abs(dataset['timestamp'].max() - DURATION) > DT
    
if __name__ == '__main__':
    os.makedirs(DATA_DIR, exist_ok = True)
 
    for situation in SITUATIONS:
        path = os.path.join(DATA_DIR, f'dataset_{situation}.csv')
        print(situation)
 
        dataset = pd.read_csv(path) if os.path.exists(path) else None
 
        if dataset is not None and stale(dataset):
            print(f'{path} has the wrong duration and is regenerated')
            dataset = None
 
        elif dataset is not None and os.environ.get('OVERWRITE') == '1':
            dataset = None
 
        if dataset is None:
            dataset = build(situation)
            dataset.to_csv(path, index = False)
            print(f'Saved {path}')
        else:
            print(f'{path} already exists, not regenerated')
 
        print(f'Boundary at {BOUNDARY / 3600:.1f} h of {DURATION / 3600:.1f}')