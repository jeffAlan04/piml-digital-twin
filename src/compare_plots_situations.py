"""
Script per confrontare la MAE dei modelli nell'esperimento con situazioni inedite
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
SERIES_DIR = os.environ.get('SERIES_DIR', os.path.join(SRC_DIR, 'series'))

SITUATION = os.environ.get('SITUATION', 'coupled_actuators')

OUTPUT_DIR = os.environ.get('COMPARISON_DIR', os.path.join(SRC_DIR, 'figures_comparison', SITUATION))

SEED = int(os.environ.get('SEED', 7))

SPLIT_ORDER = ['30_70', '20_80', '10_90', '5_95']

MODELS = [
    ('model_driven', 'Model-driven', '#D55E00', False),
    ('data_driven', 'Data-driven', '#0072B2', True),
    ('physics_informed', 'Physics-informed', '#009E73', True),
]

MEASURED_COLOR = '#9A9A9A'
HEATER_COLOR = '#E69F00'
COOLER_COLOR = '#0072B2'

def series_path(name, tag, seeded):
    suffix = f'_s{SEED}' if seeded else ''

    return os.path.join(SERIES_DIR, f'{name}_{SITUATION}_{tag}{suffix}.npz')

def load_series(tag):
    series = {}

    for name, label, color, seeded in MODELS:
        path = series_path(name, tag, seeded)

        if not os.path.exists(path):
            print(f'Missing {path}')
            return None

        series[name] = np.load(path)

    return series

def heater_intervals(hours, heater):
    intervals = []
    start = None

    for index, value in enumerate(heater):
        if value > 0.5 and start is None:
            start = hours[index]

        elif value <= 0.5 and start is not None:
            intervals.append((start, hours[index]))
            start = None

    if start is not None:
        intervals.append((start, hours[-1]))

    return intervals

def plot_sensor(axes, series, length, key, title):
    reference = series['data_driven']
    hours = reference['hours'][:length]

    axes.plot(hours, reference[f'real_{key}'][:length],
              color = MEASURED_COLOR, linewidth = 2.0, label = 'Measured', zorder = 1)

    for name, label, color, _ in MODELS:
        axes.plot(hours, series[name][f'pred_{key}'][:length],
                  color = color, linewidth = 1.3, label = label)

    axes.set_ylabel('Temperature (°C)')
    axes.set_title(title)
    axes.grid(True, alpha = 0.3)

def plot_commands(axes, series, length):
    reference = series['data_driven']
    hours = reference['hours'][:length]
    heater = reference['heater'][:length]
    cooler = reference['cooler'][:length]

    for start, end in heater_intervals(hours, heater):
        axes.axvspan(start, end, color = HEATER_COLOR, alpha = 0.18, linewidth = 0)

    axes.step(hours, cooler, color = COOLER_COLOR, linewidth = 1.3, where = 'post')
    axes.set_ylim(-0.5, 9.5)
    axes.set_yticks([0, 3, 6, 9])
    axes.set_ylabel('Cooler level')
    axes.set_xlabel('Hours')
    axes.set_title('Heater and cooler')
    axes.grid(True, alpha = 0.3)

def plot_comparison(series, path):
    length = min(len(series[name]['hours']) for name, _, _, _ in MODELS)

    figure, axes = plt.subplots(3, 1, figsize = (12.0, 7.4), sharex = True, gridspec_kw = {'height_ratios' : [3, 3, 1.2]})

    plot_sensor(axes[0], series, length, 'A', 'Sensor A')
    plot_sensor(axes[1], series, length, 'B', 'Sensor B')
    plot_commands(axes[2], series, length)
 
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc = 'upper center', ncol = 4, frameon = False, bbox_to_anchor = (0.5, 1.0))
    figure.tight_layout(rect = [0, 0, 1, 0.955])
    figure.savefig(path, dpi = 150, bbox_inches = 'tight')
    plt.close(figure)

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok = True)

    for tag in SPLIT_ORDER:
        series = load_series(tag)

        if series is None:
            print(f'Skipped {tag}')
            continue

        path = os.path.join(OUTPUT_DIR, f'comparison_{tag}_s{SEED}.png')
        plot_comparison(series, path)
        print(f'Saved {path}')