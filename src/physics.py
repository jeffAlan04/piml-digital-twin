import numpy as np

DT = 60.0

# Evoluzione di un attuatore con inerzia campionata ogni dt
def actuator_state(command, rate, gain, dt = DT, initial = 0.0):
    state = np.zeros(len(command))
    state[0] = initial
    decay = np.exp(-rate * dt) # Quanto resta della distanza dal regime dopo un passo

    for t in range(1, len(command)):
        target = gain * command[t - 1] # Valore verso cui tende con il comando corrente
        state[t] = target + (state[t - 1] - target) * decay

    return state

# Valore medio dell'attuatore all'interno di ciascun passo
def actuator_mean(command, rate, gain, dt = DT, initial = 0.0):
    state = actuator_state(command, rate, gain, dt, initial)

    target = gain * command[:-1]
    # Media dell'esponenziale sul'intervallo: 1 se l'attuatore e' lentissimo, 0 se raggiunge il regime subito
    weight = (1.0 - np.exp(-rate * dt)) / (rate * dt)

    mean = np.empty(len(command))
    mean[:-1] = target + (state[:-1] - target) * weight
    mean[-1] = state[-1]

    return mean

# Segnali degli attuatori secondo il modello approssimato: riscaldatori istantanei e raffreddatori con inerzia
def approx_signals(heater, cooler, alpha, initial_cooling = 0.0):
    heating_A = alpha[6] * heater
    heating_B = alpha[7] * heater
    cooling = actuator_mean(cooler, alpha[8], alpha[9], initial = initial_cooling)

    return heating_A, heating_B, cooling, alpha[5]

# Dato lo stato attuale, calcola lo stato il dt successivo
def step(T_A, T_B, H_A, H_B, C, params, T_out, dt = DT):
    outside_A, exchange_A, between_rooms, outside_B, exchange_B = params[:5]

    # Calcola quanti gradi al secondo stanno cambiando le due temperature in questo istante
    def derivatives(T_A, T_B):

        d_A = outside_A * (exchange_A * (T_out - T_A) + H_A - C + between_rooms * (T_B - T_A))
        d_B = outside_B * (exchange_B * (T_out - T_B) + H_B + between_rooms * (T_A - T_B))
        
        return d_A, d_B

    d_A, d_B = derivatives(T_A, T_B)

    d_A_guess, d_B_guess = derivatives(T_A + dt * d_A, T_B + dt * d_B)

    return (T_A + dt * (d_A + d_A_guess) / 2, T_B + dt * (d_B + d_B_guess) / 2)

# Segnali degli attuatori con comando costante e attuatori gia a regime
def steady_signals(heater, cooler, params, exact = True):
    heating_A = params[6] * heater
    heating_B = params[7] * heater

    if exact:
        cooling = params[8] * cooler
        T_out = params[9]
    else:
        cooling = params[9] * cooler
        T_out = params[5]

    return heating_A, heating_B, cooling, T_out

# Variazione di temperatura prevista dalle equazioni a partire da uno stato qualsiasi tenendo i comandi fermi
def predict_constant_commands(T_A, T_B, heater, cooler, params, horizon, exact = True, dt = DT):
    heating_A, heating_B, cooling, T_out = steady_signals(heater, cooler, params, exact)

    deltas = np.empty((len(T_A), 2, horizon))
    current_A, current_B = T_A.copy(), T_B.copy()

    for offset in range(horizon):
        current_A, current_B = step(current_A, current_B, heating_A, heating_B, cooling, params, T_out, dt)
        deltas[:, 0, offset] = current_A - T_A
        deltas[:, 1, offset] = current_B - T_B

    return deltas

if __name__ == '__main__':
    import model_driven_approx as approx
    from dataset import load_dataset
    from config import PREFIX

    alpha = np.load(f'model/alpha_{PREFIX}.npy')
    sim = load_dataset()[0]

    heater = sim['heater_state'].values.astype(float)
    cooler = sim['cooler_level'].values.astype(float)
    heating_A, heating_B, cooling, T_out = approx_signals(heater, cooler, alpha)

    y0 = [sim['T_A'].iloc[0], sim['T_B'].iloc[0], 0.0]
    reference = approx.simulate(sim, alpha, y0 = y0, max_step = 10.0)

    T_A = np.array([sim['T_A'].iloc[0]])
    T_B = np.array([sim['T_B'].iloc[0]])
    ours_A, ours_B = [T_A[0]], [T_B[0]]

    for t in range(len(heater) - 1):
        T_A, T_B = step(T_A, T_B, 
                        heating_A[t : t + 1], heating_B[t : t + 1], cooling[t : t + 1],
                        alpha, T_out)
        ours_A.append(T_A[0])
        ours_B.append(T_B[0])

    print(f'alpha9 (cooler rate) x dt: {alpha[8] * DT:.4f}')
    print(f'Max difference A: {np.abs(np.array(ours_A) - reference.y[0]).max():.2e} °C')
    print(f'Max difference B: {np.abs(np.array(ours_B) - reference.y[1]).max():.2e} °C')