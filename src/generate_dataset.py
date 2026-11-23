import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from room_simulator import deriv
from config import DATA_DIR, TAG, DATASET_PATH, switch_sample

DURATION = 288000
DT = 60
N_SAMPLES = DURATION // DT + 1

def generate_random_actions(duration, dt = 60, min_steps = 30, max_steps = 180, rng = None):
    rng = rng if rng is not None else np.random.default_rng()

    # Situazione iniziale
    actions = [(0, int(rng.choice([0, 1])), int(rng.integers(0, 10)))]
    t = 0

    while True:
        t += int(rng.integers(min_steps, max_steps + 1)) * dt

        if t >= duration:
            break

        actions.append((t, int(rng.choice([0, 1])), int(rng.integers(0, 10))))

    return actions

def run_simulation(actions, duration, T_A_initial, T_B_initial, dt = 60):
    t_grid = np.arange(0, duration + 1, dt)
    y0 = [T_A_initial, T_B_initial, 0.0, 0.0] # Stato inziale

    sol = solve_ivp(
        fun = deriv,
        t_span = (0, duration),
        y0 = y0,
        method = 'RK45',
        args = (actions,),
        t_eval = t_grid,
        max_step = 30.0
    )

    return sol

def sample_on_grid(sol, actions, duration, dt = 60, sigma = 0.1, rng = None):
    rng = rng if rng is not None else np.random.default_rng()
    t_grid = sol.t

    # Aggiunta di rumore gaussiano
    T_A_noisy = sol.y[0] + rng.normal(0, sigma, size=len(t_grid))
    T_B_noisy = sol.y[1] + rng.normal(0, sigma, size=len(t_grid))

    action_times = np.array([a[0] for a in actions])
    heater_states = np.array([a[1] for a in actions])
    cooler_levels = np.array([a[2] for a in actions])

    idx = np.searchsorted(action_times, t_grid, side = 'right') - 1

    # Risultati inseriti in un dataframe
    df = pd.DataFrame({
        'timestamp': t_grid,
        'T_A': T_A_noisy,
        'T_B': T_B_noisy,
        'heater_state': heater_states[idx],
        'cooler_level': cooler_levels[idx],
    })

    return df

def generate_dataset(n_simulations = 30, duration = DURATION, dt = DT, sigma = 0.1, seed = 42):
    rng = np.random.default_rng(seed)

    n_samples = N_SAMPLES
    switch_time = switch_sample(n_samples) * dt

    print(f'Samples per simulation: {n_samples}')
    
    all_dfs = []

    for sim_id in range(n_simulations):
        T_A_initial = rng.uniform(0, 30)
        T_B_initial = rng.uniform(0, 30)

        actions = generate_random_actions(duration, dt, rng = rng)
        
        sol = run_simulation(actions, duration, T_A_initial, T_B_initial, dt)
        df = sample_on_grid(sol, actions, duration, dt, sigma, rng)

        df.insert(0, 'simulation_id', sim_id)
        all_dfs.append(df)

    dataset = pd.concat(all_dfs, ignore_index = True)
    dataset.to_csv(DATASET_PATH, index = False)

    print(f'Saved {DATASET_PATH}: {n_simulations} simulations')

    return dataset, switch_time

def check_dataset(dataset, switch_time):
    portions = [
        ('train+val', dataset[dataset['timestamp'] < switch_time]),
        ('test', dataset[dataset['timestamp'] >= switch_time]),
    ]

    for name, portion in portions:
        both_active = ((portion['heater_state'] == 1) & (portion['cooler_level'] > 0)).mean()
        temps = pd.concat([portion['T_A'], portion['T_B']])

        print(f'{name}: samples {len(portion)}, '
              f'heater on {portion["heater_state"].mean():.2f}, '
              f'both active {both_active:.2f}, '
              f'cooler levels {sorted(portion["cooler_level"].unique())}, '
              f'T range [{temps.min():.2f}, {temps.max():.2f}]')

if __name__ == '__main__':
    import os
    os.makedirs(DATA_DIR, exist_ok = True)

    switch_time = switch_sample(N_SAMPLES) * DT

    if os.path.exists(DATASET_PATH) and os.environ.get('OVERWRITE') != '1':
        print(f'{DATASET_PATH} already exists')
        dataset = pd.read_csv(DATASET_PATH)
    else:
        dataset, switch_time = generate_dataset()

    print(f'Split {TAG}: first test sample {switch_sample(N_SAMPLES)} 'f'(t = {switch_time} s, {switch_time / 3600:.1f} h)')


    check_dataset(dataset, switch_time)