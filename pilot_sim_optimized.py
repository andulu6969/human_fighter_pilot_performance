import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --- Sample Data (10 records) ---
data = pd.DataFrame([
    [0.375, 0.667, 0.556, 0.6, 0.333, 0.5774],
    [0.55,  0.444, 0.778, 0.4, 0.444, 0.5705],
    [0.2,   0.556, 0.444, 0.5, 0.222, 0.7899],
    [0.75,  0.333, 0.889, 0.35,0.556, 0.2886],
    [0,     0.778, 0.333, 0.75,0.111, 0.9264],
    [1,     0.222, 1,     0.25,0.667, 0],
    [0.125, 0.889, 0.222, 1,   0.222, 1],
    [0.3,   0.556, 0.667, 0.5, 0.333, 0.7382],
    [0.625, 0.444, 0.778, 0.4, 0.444, 0.4368],
    [0.45,  0.667, 0.556, 0.6, 0.333, 0.7316]
], columns=['HR', 'SQ', 'MC', 'EL', 'ES', 'ValidatePP'])

# --- Simulation Function (parametrized weights) ---
def simulate(HR, MC, SQ, ES, EL, weights):
    w1, w2 = weights[0:2]
    w3, w4, w5 = weights[2:5]
    w6, w7 = weights[5:7]
    w8, w9 = weights[7:9]
    w10, w11 = weights[9:11]
    
    T, dt = 100, 0.1
    steps = int(T / dt)

    PF = np.zeros(steps)
    SL = np.zeros(steps)
    CL = np.zeros(steps)
    SA = np.zeros(steps)
    RT = np.zeros(steps)
    PP = np.zeros(steps)
    Lf = np.zeros(steps)
    SL_long = np.zeros(steps)
    PP_long = np.zeros(steps)

    PF[0], SL[0], CL[0], SA[0], RT[0], PP[0] = 0.3, 0.2, 0.4, 0.6, 0.3, 0.8
    Lf[0], SL_long[0], PP_long[0] = 0.3, 0.2, 0.7

    alpha = {'PF': 0.1, 'SL': 0.1, 'CL': 0.1, 'SA': 0.1, 'RT': 0.1,
             'PP': 0.1, 'Lf': 0.2, 'SLlong': 0.2, 'PPlong': 0.2}

    for t in range(1, steps):
        ef = 1 - SQ
        dampen = 1 - EL

        desired_PF = np.clip(w1 * HR + w2 * ef, 0, 1)
        desired_SL = np.clip(dampen * (w3 * HR + w4 * MC + w5 * ES), 0, 1)
        desired_CL = np.clip(dampen * (w6 * PF[t-1] + w7 * SL[t-1]), 0, 1)
        desired_SA = np.clip(w8 * EL + w9 * (1 - CL[t-1]), 0, 1)
        desired_RT = np.clip(0.05 + max(0, w10 * CL[t-1] + w11 * (1 - SA[t-1])), 0, 1)
        desired_PP = np.clip(SA[t-1] + (1 - RT[t-1]) - CL[t-1] - SL_long[t-1] - Lf[t-1], 0, 1)

        PF[t] = PF[t-1] + dt * alpha['PF'] * (desired_PF - PF[t-1])
        SL[t] = SL[t-1] + dt * alpha['SL'] * (desired_SL - SL[t-1])
        CL[t] = CL[t-1] + dt * alpha['CL'] * (desired_CL - CL[t-1])
        SA[t] = SA[t-1] + dt * alpha['SA'] * (desired_SA - SA[t-1])
        RT[t] = RT[t-1] + dt * alpha['RT'] * (desired_RT - RT[t-1])
        PP[t] = PP[t-1] + dt * alpha['PP'] * (desired_PP - PP[t-1])

        dLf = alpha['Lf'] * (PF[t] - Lf[t-1]) * (1 - Lf[t-1]) * Lf[t-1]
        Lf[t] = Lf[t-1] + dt * dLf

        dSLlong = alpha['SLlong'] * (SL[t] - SL_long[t-1]) * (1 - SL_long[t-1]) * SL_long[t-1]
        SL_long[t] = SL_long[t-1] + dt * dSLlong

        dPPlong = alpha['PPlong'] * (PP[t] - PP_long[t-1]) * (1 - PP_long[t-1]) * PP_long[t-1]
        PP_long[t] = PP_long[t-1] + dt * dPPlong

    return PP[-1]

# --- Loss Function (MSE) ---
def loss_function(weights):
    preds = []
    for _, row in data.iterrows():
        pred = simulate(row['HR'], row['MC'], row['SQ'], row['ES'], row['EL'], weights)
        preds.append(pred)
    return np.mean((np.array(preds) - data['ValidatePP'].values) ** 2)

# --- Initial Weights (summing to 1 in each group) ---
init_weights = np.array([
    0.5, 0.5,         # w1 + w2 = 1
    0.3, 0.4, 0.3,    # w3 + w4 + w5 = 1
    0.4, 0.6,         # w6 + w7 = 1
    0.6, 0.4,         # w8 + w9 = 1
    0.5, 0.5          # w10 + w11 = 1
])

# --- Constraints for weight sums per group ---
constraints = [
    {'type': 'eq', 'fun': lambda w: w[0] + w[1] - 1},
    {'type': 'eq', 'fun': lambda w: w[2] + w[3] + w[4] - 1},
    {'type': 'eq', 'fun': lambda w: w[5] + w[6] - 1},
    {'type': 'eq', 'fun': lambda w: w[7] + w[8] - 1},
    {'type': 'eq', 'fun': lambda w: w[9] + w[10] - 1},
]

# --- Bounds (all weights between 0 and 1) ---
bounds = [(0, 1)] * len(init_weights)

# --- Run Optimization ---
result = minimize(loss_function, init_weights, bounds=bounds, constraints=constraints)

# --- Display Results ---
if result.success:
    print("Optimized Weights:")
    w = result.x
    print(f"PF weights:      w1={w[0]:.3f}, w2={w[1]:.3f}")
    print(f"SL weights:      w3={w[2]:.3f}, w4={w[3]:.3f}, w5={w[4]:.3f}")
    print(f"CL weights:      w6={w[5]:.3f}, w7={w[6]:.3f}")
    print(f"SA weights:      w8={w[7]:.3f}, w9={w[8]:.3f}")
    print(f"RT weights:      w10={w[9]:.3f}, w11={w[10]:.3f}")
    print("\nFinal MSE Loss:", result.fun)
else:
    print("Optimization failed:", result.message)
