"""
Inserisce in un file csv la tabella con le metriche dei modelli, mediati sui tre semi per le reti neurali
"""
import os
import pandas as pd

RESULTS_FILE = os.environ.get('RESULTS_FILE', 'results_seeds/results.csv')

# Ordine delle configurazioni come nello sweep, dalla piu' ricca alla piu' povera
SPLIT_ORDER = ['70_30', '50_50', '30_70', '20_80', '10_90', '5_95']

results = pd.read_csv(RESULTS_FILE)

# Media sui seed, separatamente per configurazione e per modello
summary = results.groupby(['tag', 'model']).agg(
    seeds = ('seed', 'count'),
    mse_mean = ('mse', 'mean'),
    mae_mean = ('mae', 'mean'),
    mae_std = ('mae', 'std'),
    rmse_mean = ('rmse', 'mean'),
    r2_mean = ('r2', 'mean'),
    test_samples = ('test_samples', 'first')
).reset_index()

# Riordina le configurazioni: senza questo l'ordine sarebbe alfabetico
summary['tag'] = pd.Categorical(summary['tag'], categories = SPLIT_ORDER, ordered = True)
summary = summary.sort_values(['tag', 'model'])

print(summary.to_string(index = False, float_format = lambda value: f'{value:.4f}'))

# Tabella compatta: una riga per configurazione, una colonna per modello
print()
mae_table = summary.pivot(index = 'tag', columns = 'model', values = 'mae_mean')
print('MAE averaged over seeds')
print(mae_table.to_string(float_format = lambda value: f'{value:.4f}'))

summary_path = os.path.join(os.path.dirname(RESULTS_FILE), 'summary.csv')
summary.to_csv(summary_path, index = False)
print(f'\nSaved to {summary_path}')