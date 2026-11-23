"""
Addestramento della PINN: stessa rete del modello data-driven, con un termine fisico aggiunto nella loss
"""
import os
import tensorflow as tf
import numpy as np
from dataset import load_dataset, split_simulations, compute_stats, normalize_simulations, make_sliding_windows, map_XY
from collocation import build_collocation_from_data
from model import SeqGen
from config import TRAIN_FRAC, VAL_FRAC, DATASET_PATH, PREFIX, PINN_RUN, SEED, LAMBDA_PHYSICS, PHYSICS_MODEL

print(f'Training on {DATASET_PATH}', flush = True)
print(f'Physics: {PHYSICS_MODEL}, lambda: {LAMBDA_PHYSICS}', flush = True)

os.makedirs('model', exist_ok = True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

# Hyperparameters: identici al modello data-driven, la rete non cambia
num_layers = 4
num_heads = 4
d_model = 64
dff = 128
prediction_steps = 10
dropout_rate = 0.1
batch_size = 128
epochs = 100 # Massimo di epoche
learning_rate = 0.001

simulations = load_dataset()
train_sims, val_sims, _ = split_simulations(simulations, TRAIN_FRAC, VAL_FRAC)

mean, std = compute_stats(train_sims)

train_norm = normalize_simulations(train_sims, mean, std)
val_norm = normalize_simulations(val_sims, mean, std)

window_size = prediction_steps + 1

X_data, Y_data = map_XY(make_sliding_windows(train_norm, window_size), prediction_steps)
X_val, Y_val = map_XY(make_sliding_windows(val_norm, window_size), prediction_steps)

exact = (PHYSICS_MODEL == 'exact')
params = np.load(f'model/{"beta" if exact else "alpha"}_{PREFIX}.npy')

X_physics, Y_physics = build_collocation_from_data(X_data, params, prediction_steps, mean, std, exact)

X_train = np.concatenate([X_data, X_physics])
Y_train = np.concatenate([Y_data, Y_physics])
weights = np.concatenate([np.ones(len(X_data)), np.full(len(X_physics), LAMBDA_PHYSICS)]).astype(np.float32)
weights = np.repeat(weights[:, None], 2, axis = 1)

print(f'Data rows: {len(X_data)}, collocation rows: {len(X_physics)}', flush = True)
print(f'Target RMS: data {np.sqrt(np.mean(Y_data ** 2)):.4f}, physics {np.sqrt(np.mean(Y_physics ** 2)):.4f}', flush = True)

# Creazione del modello
model = SeqGen(
    num_layers = num_layers,
    num_heads = num_heads,
    d_model = d_model,
    dff = dff,
    prediction_steps = prediction_steps,
    dropout_rate = dropout_rate
)

# Regressione: Adam come ottimizzatore e MSE come loss
model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate = learning_rate),
    loss = tf.keras.losses.MeanSquaredError()
)

# Ferma il training se la val_loss non migliora per 10 epoche e ripristina i pesi migliori
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor = 'val_loss',
    patience = 15,
    restore_best_weights = True
)

# Salva il modello solo quando la val_loss migliora
model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath = f'model/best_model_pinn_{PINN_RUN}.keras', # Ogni configurazione salva il suo
    monitor = 'val_loss',
    save_best_only = True
)

# Training. La validazione resta di soli dati veri: l'early stopping deve
# fermarsi sull'errore rispetto alle misure, non su un obiettivo misto
model.fit(
    X_train,
    Y_train,
    sample_weight = weights,
    batch_size = batch_size,
    epochs = epochs,
    callbacks = [early_stopping, model_checkpoint],
    validation_data = (X_val, Y_val)
)

print(f'Model parameters: {model.count_params()}')

# Salva mean e std
np.savez(f'model/norm_stats_pinn_{PINN_RUN}.npz', mean = mean, std = std) # Ogni configurazione salva le sue
print(f'Stats saved: mean = {mean:.4f}, std = {std:.4f}')