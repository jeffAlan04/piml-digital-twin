import os
import csv
import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset import load_dataset, split_simulations
from model import SeqGen
from config import TRAIN_FRAC, VAL_FRAC, TAG, SEED, PINN_RUN, LAMBDA_PHYSICS, FIGURES_DIR, RUN, SERIES_DIR
from results import save_row

EXAMPLE = 28

PINN_RESULTS = 'results_pinn.csv'

# Carica il modello
model = tf.keras.models.load_model(f'model/best_model_pinn_{PINN_RUN}.keras', custom_objects = {'SeqGen' : SeqGen})

# Carica le statistiche
stats = np.load(f'model/norm_stats_pinn_{PINN_RUN}.npz')
mean = stats['mean'] 
std = stats['std']

simulations = load_dataset()
_, _, test_sims = split_simulations(simulations, TRAIN_FRAC, VAL_FRAC) # Ottiene le simulazioni test
dt = 60

def metrics(pred, real):
    # Metriche
    mse = np.mean((pred - real) ** 2)
    mae = np.mean(np.abs(pred - real))
    rmse = np.sqrt(mse)
    ss_tot = np.sum((real - np.mean(real)) ** 2)
    ss_res = np.sum((real - pred) ** 2)
    r2 = 1 - ss_res / ss_tot

    return mse, mae, rmse, r2
        
# Lunghezza della porzione di test set più corta
length = min(len(c) for c in test_sims)
# Numero di porzioni nel test set
count = len(test_sims)

real_A = np.stack([c['T_A'].values[:length] for c in test_sims])
real_B = np.stack([c['T_B'].values[:length] for c in test_sims])
heater = np.stack([c['heater_state'].values[:length] for c in test_sims])
cooler = np.stack([c['cooler_level'].values[:length] for c in test_sims]) / 9.0

# Prima temperatura di ogni simulazione normalizzata
TA = (real_A[:, 0] - mean) / std
TB = (real_B[:, 0] - mean) / std

example = min(EXAMPLE, count - 1)

preds_A = np.zeros((count, length)); preds_A[:, 0] = real_A[:, 0]
preds_B = np.zeros((count, length)); preds_B[:, 0] = real_B[:, 0]

zeros, ones = np.zeros(count), np.ones(count)

stride = 10

for start in range(0, length - 1, stride):
    # Mette insieme temperatura attuale di A, B e azioni degli attuatori
    X = np.stack([
        np.stack([zeros, zeros, TA], axis = 1), # Sensore A: tipo 0, stanza 0
        np.stack([zeros, ones, TB], axis = 1), # Sensore B: tipo 0, stanza 1
        np.stack([ones, zeros, heater[:, start]], axis = 1), # heater: tipo 1, stanza 0
        np.stack([2 * ones, zeros, cooler[:, start]], axis = 1), # cooler: tipo 2, stanza 0
    ], axis = 1).astype(np.float32)

    # Variazioni di temperatura dei dieci istanti successivi
    D = model(X, training = False).numpy()

    # Istanti ancora da riempire: dieci, o meno se il blocco finale e' corto
    remaining = min(stride, length - 1 - start)

    # Tutte le dieci previsioni vengono usate, non solo la prima
    for offset in range(remaining):
        preds_A[:, start + 1 + offset] = (TA + D[:, 0, offset]) * std + mean
        preds_B[:, start + 1 + offset] = (TB + D[:, 1, offset]) * std + mean

    # Il blocco successivo riparte dall'ultimo istante previsto
    TA = TA + D[:, 0, remaining - 1]
    TB = TB + D[:, 1, remaining - 1]

mse, mae, rmse, r2 = metrics(np.concatenate([preds_A, preds_B]),np.concatenate([real_A,  real_B]))

print(f"MSE {mse:.4f}  MAE {mae:.4f} °C  RMSE {rmse:.4f} °C  R2 {r2:.4f}")

save_row(TAG, SEED, f'pinn lambda={LAMBDA_PHYSICS:g}', mse, mae, rmse, r2, length)

hours = test_sims[example]['timestamp'].values[:length] / 3600

os.makedirs(SERIES_DIR, exist_ok = True)
np.savez(f'{SERIES_DIR}/physics_informed_{RUN}.npz', 
         hours = hours,
         real_A = real_A[example], real_B = real_B[example],
         pred_A = preds_A[example], pred_B = preds_B[example],
         heater = heater[example], cooler = cooler[example] * 9)


fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

axes[0].plot(hours, real_A[example], 'b-', linewidth=1.5, label='Real')
axes[0].plot(hours, preds_A[example], 'r-', linewidth=1.5, label='Predicted')
axes[0].set_ylabel('Temperature (°C)')
axes[0].set_title('Sensor A')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(hours, real_B[example], 'b-', linewidth=1.5, label='Real')
axes[1].plot(hours, preds_B[example], 'r-', linewidth=1.5, label='Predicted')
axes[1].set_ylabel('Temperature (°C)')
axes[1].set_title('Sensor B')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].step(hours, heater[example], 'r-', linewidth=1.5, where='post')
axes[2].set_ylabel('On/Off')
axes[2].set_title('Heater')
axes[2].set_yticks([0, 1])
axes[2].grid(True, alpha=0.3)

axes[3].step(hours, cooler[example] * 9, 'b-', linewidth=1.5, where='post')
axes[3].set_ylim(-0.5, 9.5)
axes[3].set_yticks(range(0, 10))
axes[3].set_ylabel('Level')
axes[3].set_title('Cooler')
axes[3].set_xlabel('Hours')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs(FIGURES_DIR, exist_ok = True)
plt.savefig(f'{FIGURES_DIR}/pinn_{RUN}.png', dpi = 150, bbox_inches = 'tight')
plt.close()