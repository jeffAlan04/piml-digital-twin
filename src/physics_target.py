"""
Calcola con le equazioni fisiche i bersagli del secondo blocco dell'addestramento physics-informed: 
di quanto cambia la temperatura per ogni finestra nei dati, secondo la fisica
"""

import numpy as np
from physics import predict_constant_commands

def build_physics_target(X_data, params, prediction_steps, mean, std, exact = True):
    # Stato e comandi dell'ultimo istante di ogni finestra
    T_A = X_data[:, 0, 2] * std + mean
    T_B = X_data[:, 1, 2] * std + mean
    heater = X_data[:, 2, 2]
    cooler = X_data[:, 3, 2] * 9.0

    # Risolve le equazioni con comandi costanti
    deltas = predict_constant_commands(T_A, T_B, heater, cooler, params, prediction_steps, exact)

    # Stesse finestre di ingresso
    return X_data.copy(), (deltas / std).astype(np.float32)

if __name__ == '__main__':
    from scipy.integrate import solve_ivp
    from model_driven_approx import deriv_alpha
    from config import PREFIX

    alpha = np.load(f'model/alpha_{PREFIX}.npy')
    horizon = 10

    # Stati di prova fissi con diverse combinazioni di comandi
    T_A = np.array([18.0, 22.0, 25.0, 28.0])
    T_B = np.array([19.0, 21.0, 26.0, 27.0])
    heater = np.array([0.0, 1.0, 0.0, 1.0])
    cooler = np.array([0.0, 3.0, 6.0, 9.0])

    deltas = predict_constant_commands(T_A, T_B, heater, cooler, alpha, horizon, exact = False)

    for index in range(len(T_A)):
        # Comandi fermi per tutta la finestra
        commands = lambda time: (heater[index], cooler[index])
        # Raffreddatore già a regime: con il comando costante non si muove più
        y0 = [T_A[index], T_B[index], alpha[9] * cooler[index]]

        solution = solve_ivp(deriv_alpha, (0, horizon * 60), y0, t_eval = [horizon * 60], args = (alpha, commands), method = 'RK45', max_step = 1.0)

        print(f'A {deltas[index, 0, -1]: .6f} vs {solution.y[0, -1] - T_A[index]: .6f}   '
              f'B {deltas[index, 1, -1]: .6f} vs {solution.y[1, -1] - T_B[index]: .6f}')



