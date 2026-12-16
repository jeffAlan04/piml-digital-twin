# piml-digital-twin

Code accompanying the Bachelor's thesis **"Digital Twin in uno scenario di smart home: confronto fra approcci data-driven, model-driven e physics-informed"**

This project compares three approaches to building a Digital Twin predictive model, as the amount of data available for training varies:

| Approach | What it uses | Main idea |
| -------------------- | ---------------- | ------------------------------------------------------------------------------------------ |
| **Data-driven** | Data only | A transformer encoder-decoder learns temperature evolution from measurements alone. |
| **Model-driven** | Equations + data | Approximate differential equations with 8 parameters estimated using least squares. |
| **Physics-informed** | Data + equations | The same network as the data-driven approach, but also trained on equation-based predictions (weight λ). |

## Scenario

A simulated smart home consisting of two rooms (A and B), two temperature sensors, two heaters (controlled by a single command), one cooler (in room A, levels 0–9), and a constant outdoor temperature of 15 °C.

- 30 independent simulations, each lasting 80 hours, with one sample per minute (144,030 samples in total).
- Gaussian sensor noise σ = 0.1 °C, resulting in a theoretical error threshold (MAE) of approximately 0.08 °C.
- Prediction horizon: 10 minutes.

## Research questions

1. Can physics with an **incorrect underlying structure** still be useful?
2. Which of the three approaches **degrades first** as the amount of data decreases, and by how much?

## How the physics-informed approach works

The network is identical to the data-driven one (same architecture, hyperparameters, and number of parameters). Only the training set differs: each window has two targets — the measured temperature variation (weight 1) and the variation calculated by integrating the approximate equations (weight λ, with λ = 1 in this project).

Minimizing the loss results in the weighted average of the two targets:

```python
y_mixed = (y_data + λ * y_physics) / (1 + λ)
```

Validation uses measured targets only. This ensures that any difference compared with the data-driven approach can be attributed solely to the physics term.

## Main results

MAE (°C) on the test portion, for different training/validation data splits (neural network results are averaged over 3 random seeds):

| Configuration | Model-driven | Data-driven | Physics-informed |
| -------------- | ------------ | ----------- | ---------------- |
| 70/30 | 0.218 | 0.200 | 0.194 |
| 50/50 | 0.222 | 0.248 | 0.236 |
| 30/70 | 0.231 | 0.344 | 0.205 |
| 20/80 | 0.233 | 0.500 | 0.278 |
| 10/90 | 0.255 | 0.550 | 0.355 |
| 5/95 | 0.403 | 1.357 | 0.539 |

- With plenty of data, the choice of model has little impact.
- With limited data, the data-driven approach degrades more significantly; at a 5/95 split, the physics-informed approach reduces the error by 0.818 °C.
- Under previously unseen conditions (commands not present in the training data), physics is helpful only where the corresponding information is also available in the data.

Further details, limitations, and future work are discussed in the thesis.

## Repository structure

```text
piml-digital-twin/
├── README.md
└── src/
    ├── data/
    ├── figures_comparison/
    │   ├── coupled_actuators/
    │   └── long_commands/
    ├── figures_seeds/
    ├── figures_situations/
    │   ├── coupled_actuators/
    │   └── long_commands/
    ├── model/
    ├── results_seeds/
    ├── results_situations/
    ├── series/
    │
    ├── compare_plots.py
    ├── compare_plots_situations.py
    ├── config.py
    ├── dataset.py
    ├── evaluate_data_driven.py
    ├── evaluate_model_driven.py
    ├── evaluate_pinn.py
    ├── generate_dataset.py
    ├── generate_dataset_situations.py
    ├── model_driven_approx.py
    ├── model.py
    ├── physics.py
    ├── physics_target.py
    ├── results.py
    ├── room_simulator.py
    ├── summary.py
    ├── summary_situations.py
    ├── sweep_situations.py
    ├── sweep_split.py
    ├── train_pinn.py
    └── train.py
```

The scripts are independent and are executed sequentially by a control program. Each stage writes a file that subsequent stages read:

1. Dataset generation (the dataset is saved once and reused if it already exists).
2. Estimation of the model-driven parameters α (this must run before the physics-informed stage, which uses its physics).
3. Training and evaluation of the two neural networks.

The configuration (training splits, random seed, λ weight, and output directories) is passed to the scripts through environment variables and read by a single module. No code changes are required when switching between configurations.

## Requirements

- Python 3
- NumPy, pandas, SciPy, Matplotlib
- TensorFlow (Keras API)

```bash
pip install numpy pandas scipy matplotlib tensorflow
```

## Running the experiments

> Replace this with the actual name of the control program.

```bash
python run_experiments.py
```

Trained models, normalization statistics, and per-seed figures are not version-controlled (see `.gitignore`); they are regenerated by running the scripts.

The dataset is generated using a fixed random seed, ensuring that the same data is used across all experiments.

## Reproducibility

- **Dataset:** fixed random seed, independent of the configuration.
- **Neural networks:** three random seeds per configuration, set in both NumPy and TensorFlow.
- **Model-driven approach:** no random components; one parameter estimation per configuration.
- **Traceability:** each generated file includes the configuration in its filename; each results row records both the configuration and the random seed.

## References

The architecture and device representation `[type, location, state]` are inspired by Ciabattini et al. (*Digital Twin of IoT systems based on transformers*).
