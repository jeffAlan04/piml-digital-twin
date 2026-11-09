import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from dataset import load_dataset, split_simulations
from config import TRAIN_FRAC, VAL_FRAC, TAG, IS_REFERENCE

ALPHA_NAMES = [f'alpha{i}' for i in range(1, 11)]

ALPHA_REFERNCE = np.array([
    0.001, # alpha1
    0.1, # alpha2
    0.1, # alpha3
    0.002, # alpha4
    0.1, # alpha5
    15.0, # alpha6
    1.0, # alpha7
    0.5, # alpha8
    np.nan, # alpha9
    0.1 # alpha10
])

ALPHA7 = 1.0
ADJUSTABLE = [0, 1, 2, 3, 4, 5, 7, 8, 9] # Tutti tranne 7

ALPHA_LOWER = np.array([1e-5, 1e-3, 1e-3, 1e-5, 1e-3, -20.0, 1e-2, 1e-2, 1e-5, 1e-3])
ALPHA_UPPER = np.array([1e-1, 10.0, 10.0, 1e-1, 10.0, 50.0, 100., 100., 1e-1, 10.0])

IDENTIFIABLE = [i for i in ADJUSTABLE if i != 8]

def make_commands(sim):
    timestamp = sim['timestamp'].values.astype(float) # Estrae il timestamp
    heater = sim['heater_state'].values.astype(float) # Estrae lo stato dell'heater
    cooler = sim['cooler_level'].values.astype(float) # Estrae il livello del cooler
    last = len(timestamp) - 1 # Indice massimo valido

    def commands(time):
        active_row = int(np.clip(np.searchsorted(timestamp, time, side = 'right') - 1, 0, last)) # Cerca l'ultima riga con timestamp <= time
        return heater[active_row], cooler[active_row]

    return commands

def deriv_alpha(t, y, alpha, commands):
    T_A, T_B, C = y # Vettore di stato
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = alpha

    heater_state, cooler_level = commands(t) # Azioni degli attutatori all'istante t

    H_A = a7 * heater_state
    H_B = a8 * heater_state

    dT_A = a1 * (a2 * (a6 - T_A) + H_A - C + a3 * (T_B - T_A)) # Differenza di temperatura al secondo in questo istante nella stanza A
    dT_B = a4 * (a5 * (a6 - T_B) + H_B + a3 * (T_A - T_B)) # Differenza di temperatura al secondo in questo istante nella stanza B
    dC = a9 * (a10 * cooler_level - C) # Cooler con inerzia

    return [dT_A, dT_B, dC]

def simulate(sim, alpha, y0 = None, max_step = 60.0):
    t_grid = sim['timestamp'].values.astype(float) # Griglia temporale campionata ogni 60 secondi
    commands = make_commands(sim)

    # Stato di partenza
    if y0 is None:
        _, cooler0 = commands(t_grid[0])
        # Temperature misurate al primo campione e riscaldatori spenti
        y0 = [sim['T_A'].iloc[0], sim['T_B'].iloc[0], alpha[9] * cooler0]

    return solve_ivp(
        deriv_alpha, 
        (t_grid[0], t_grid[-1]), 
        y0, 
        t_eval = t_grid, 
        args = (alpha, commands), 
        method = 'RK45', 
        max_step = max_step
    )

def residuals(alpha, sims, max_step = 60.0):
    errors = []

    for sim in sims:
        # Simula la porzione di simulazione con questi parametri
        sol = simulate(sim, alpha, max_step = max_step)
        if sol.y.shape[1] != len(sim):
            return np.full(2 * sum(len(s) for s in sims), 1e3)
        
        errors.append(sol.y[0] - sim['T_A'].values)
        errors.append(sol.y[1] - sim['T_B'].values)
    
    return np.concatenate(errors)

def initial_guess(sims, cooler_rate = 2e-2):
    rows, dTdt_A, dTdt_B = [], [], []

    for sim in sims:
        T_A = sim['T_A'].values
        T_B = sim['T_B'].values
        heater = sim['heater_state'].values.astype(float)
        cooler = sim['cooler_level'].values.astype(float)

        # Distanza di 60 secondi fra due campioni
        step = sim['timestamp'].values[1] - sim['timestamp'].values[0]

        dTdt_A.append((T_A[2:] - T_A[:-2]) / (2 * step))
        dTdt_B.append((T_B[2:] - T_B[:-2]) / (2 * step))

        # Restituisce 30 matrici
        rows.append(np.column_stack([
            np.ones(len(T_A) - 2), # 1
            T_A[1 : -1], # Temperatura di A 
            T_B[1 : -1], # Temperatura di B
            heater[1 : -1], # Heater
            cooler[1 : - 1] # Cooler
        ]))

    predictors = np.vstack(rows)
    coef_A, *_ = np.linalg.lstsq(predictors, np.concatenate(dTdt_A), rcond = None)
    coef_B, *_ = np.linalg.lstsq(predictors, np.concatenate(dTdt_B), rcond = None)

    outside_A, self_A, from_B, heater_A, cooler_A = coef_A
    outside_B, from_A, self_B, heater_B, cooler_B = coef_B

    """
    H_A = a7 * heater
    H_B = a8 * heater
    C = a10 * cooler

    dT_A/dt = a1[a2(a6 - T_A) + H_A - C + a3(T_B - T_A)]
    = a1[a2(a6 - T_A) + a7 * heater - a10 * cooler + a3(T_B - T_A)]
    = a1a2(a6 - T_A) + a1a7 * heater - a1a10 * cooler + a1a3(T_B - T_A)
    = a1a2 * a6 - a1a2 * T_A + a1a7 * heater - a1a10 * cooler + a1a3 * T_B - a1a3 * T_A
    = (a1a2 * a6) + (-a1a2 - a1a3) * T_A + (a1a3) * T_B + (a1a7) * heater + (-a1a10) * cooler
    = (outside_A) + (self_A * T_A) + (from_B * T_B) + (heater_A * heater) + (cooler_A * cooler)
    
    dT_B/dt = a4[a5(a6-T_B) + H_B + a3(T_A - T_B)]
    = (a4a5 * a6) + (a4a3) * T_A + ((-a4a5 - a4a3) * T_B) + (a4a8 * heater) + 0 * cooler

    - self_A = quanto A si raffredda da sola
    - from_B = quanto B scalda A attraverso la parete
    - self_B = quanto B si raffredda da sola
    - from_A = quanto A scalda B attraverso la parete

    """

    a1 = heater_A / ALPHA7
    a2 = (-self_A - from_B) / a1
    a3 = from_B / a1
    a4 = from_A / a3
    a5 = (-self_B - from_A) / a4
    a6 = outside_A / (a1 * a2)
    a8 = heater_B / a4
    a10 = -cooler_A / a1

    return np.array([a1, a2, a3, a4, a5, a6, ALPHA7, a8, cooler_rate, a10])

# Inserisce a7 fra i parametri
def rebuild_alpha(adjustable_values):
    alpha = np.empty(10)
    alpha[ADJUSTABLE] = adjustable_values
    alpha[6] = ALPHA7
    return alpha

# Passa 10 valori a residual
def residuals_adjustable(adjustable_values, sims, max_step = 60.0):
    return residuals(rebuild_alpha(adjustable_values), sims, max_step)

def fit_alpha(sims, alpha_guess, max_step = 300.0, verbose = 1):
    result = least_squares(
        residuals_adjustable, # Funzione che misura l'errore
        alpha_guess[ADJUSTABLE], # Nove valori del guess iniziale
        args = (sims, max_step), # Argomenti passati alla funzione: porzioni da usare e passo con cui integrare
        bounds = (ALPHA_LOWER[ADJUSTABLE], ALPHA_UPPER[ADJUSTABLE]), # Limiti
        x_scale = np.abs(alpha_guess[ADJUSTABLE]), 
        verbose = verbose,
    )
    return rebuild_alpha(result.x), result
"""
def plot_simulation(sim, beta, title = ''):
    sol = simulate(sim, beta)
    hours = sim['timestamp'].values / 3600

    fig, axes = plt.subplots(6, 1, figsize = (12, 12), sharex = True, gridspec_kw = {'height_ratios': [2, 2, 2, 2, 1, 1]})

    axes[0].plot(hours, sim['T_A'].values, 'b-', linewidth=1.5, label='Real')
    axes[0].set_ylabel('Temperature (°C)')
    axes[0].set_title('Sensor A Measured')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hours, sol.y[0], 'r-', linewidth=1.5, label='Predicted')
    axes[1].set_ylabel('Temperature (°C)')
    axes[1].set_title('Sensor A Predicted')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(hours, sim['T_B'].values, 'b-', linewidth=1.5, label='Real')
    axes[2].set_ylabel('Temperature (°C)')
    axes[2].set_title('Sensor B Measured')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(hours, sol.y[1], 'r-', linewidth=1.5, label='Predicted')
    axes[3].set_ylabel('Temperature (°C)')
    axes[3].set_title('Sensor B Predicted')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    axes[4].step(hours, sim['heater_state'], 'r-', linewidth=1.5, where='post')
    axes[4].set_ylabel('On/Off')
    axes[4].set_title('Heater')
    axes[4].set_yticks([0, 1])
    axes[4].grid(True, alpha=0.3)

    axes[5].step(hours, sim['cooler_level'], 'b-', linewidth=1.5, where='post')
    axes[5].set_ylim(-0.5, 9.5)
    axes[5].set_yticks(range(0, 10, 3))
    axes[5].set_ylabel('Level')
    axes[5].set_title('Cooler')
    axes[5].set_xlabel('Hours')
    axes[5].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return sol
"""

if __name__ == '__main__':
    sims = load_dataset('data/dataset.csv') # Carica le simulazioni
    train, val, test = split_simulations(sims, TRAIN_FRAC, VAL_FRAC)

    fit_set = [pd.concat([t, v], ignore_index = True)
               for t, v in zip(train, val)]

    alpha_guess = initial_guess(fit_set)
    ratios = alpha_guess / ALPHA_REFERNCE
    worst_ratio = max(np.nanmax(ratios), 1 / np.nanmin(ratios))
    print(f'Worst ratio: {worst_ratio:.2f}')
    print(f'Initial MAE:' f'{np.abs(residuals(alpha_guess, fit_set, 300.)).mean():.4f}\n')

    alpha_estimated, result = fit_alpha(fit_set, alpha_guess)

    print(f'\nFinal MAE:'f'{np.abs(result.fun).mean():.4f}\n')
    for name, guessed, estimated, true in zip(ALPHA_NAMES, alpha_guess, alpha_estimated, ALPHA_REFERNCE):
        print(f'{name:8s}{guessed:12.5g}{estimated:12.5g}{true:11.5g}')

    np.save(f'model/alpha_{TAG}.npy', alpha_estimated)

    if IS_REFERENCE:
        fit_portions = [s.iloc[:12 * 60 + 1] for s in fit_set]

        reference_estimated, reference = fit_alpha(fit_portions, alpha_guess, verbose = 0)
        reference_mae = np.abs(reference.fun).mean()

        print(f'{"perturbation":>14s}{"best MAE":>11s}{"worst MAE":>11s}'f'{"worst drift":>13s}{"parameter":>12s}{"others":>10s}')

        rng = np.random.default_rng(1)

        for k in [1.5, 2.0, 3.0, 5.0]:
            best_mae, worst_mae = np.inf, 0.0
            worst_drift, worst_name = 0.0, ''
            worst_drift_id = 0.0

            for attempt in range(3):
                perturbed = alpha_guess * np.exp(rng.uniform(-np.log(k), np.log(k), 10))
                perturbed[6] = ALPHA7
                perturbed = np.clip(perturbed, ALPHA_LOWER, ALPHA_UPPER)

                estimated, res = fit_alpha(fit_portions, perturbed, verbose = 0)
                mae = np.abs(res.fun).mean()
                best_mae = min(best_mae, mae)
                worst_mae = max(worst_mae, mae)

                drift = np.abs(estimated - reference_estimated) / np.abs(reference_estimated)
                if drift.max() > worst_drift:
                    worst_drift = drift.max()
                    worst_name = ALPHA_NAMES[int(np.argmax(drift))]

                worst_drift_id = max(worst_drift_id, drift[IDENTIFIABLE].max())

            print(f'{f"{k}x":>14s}{best_mae:11.4f}{worst_mae:11.4f}'f'{worst_drift:12.1%}{worst_name:>12s}{worst_drift_id:9.1%}')


    # plot_simulation(train[0], beta_estimated, 'Parametri stimati vs misure')



