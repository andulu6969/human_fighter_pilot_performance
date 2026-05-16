# GUI-Based Python Simulation of Fighter Pilot Performance (Clear Previous Graphs)
# Requires: tkinter, numpy, matplotlib, pandas

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- Simulation function ---
def run_simulation(HR, MC, SQ, ES, EL):
    T = 100
    dt = 0.1
    steps = int(T / dt)
    time = np.linspace(0, T, steps)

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

    w1, w2 = 0.6, 0.4
    w3, w4, w5 = 0.2, 0.5, 0.3
    w6, w7 = 0.3, 0.7
    w8, w9 = 0.7, 0.3
    w10, w11 = 0.6, 0.4

    alpha = {'PF': 0.1, 'SL': 0.1, 'CL': 0.1, 'SA': 0.1, 'RT': 0.1, 'PP': 0.1, 'Lf': 0.2, 'SLlong': 0.2, 'PPlong': 0.2}

    for t in range(1, steps):
        ef = 1 - SQ
        dampen = 1 - EL

        desired_PF = min(1, max(0, w1 * HR + w2 * ef))
        desired_SL = min(1, max(0, dampen * (w3 * HR + w4 * MC + w5 * ES)))
        desired_CL = min(1, max(0, dampen * (w6 * PF[t-1] + w7 * SL[t-1])))
        desired_SA = min(1, max(0, w8 * EL + w9 * (1 - CL[t-1])))
        desired_RT = min(1, max(0, 0.05 + max(0, w10 * CL[t-1] + w11 * (1 - SA[t-1]))))
        desired_PP = min(1, max(0, SA[t-1] + (1 - RT[t-1]) - CL[t-1] - SL_long[t-1] - Lf[t-1]))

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

    return time, PF, SL, CL, SA, RT, PP, Lf, SL_long, PP_long

# --- GUI Setup ---
root = tk.Tk()
root.title("Pilot Performance Simulation")

# Input Frame
input_frame = tk.Frame(root)
input_frame.pack(side=tk.TOP, pady=10)

entries = {}
labels = {
    'HR': 'Heart Rate', 'MC': 'Mission Complexity', 'SQ': 'Sleep Quality',
    'ES': 'Environmental Stress', 'EL': 'Experience Level'
}
defaults = {'HR': 0.4, 'MC': 0.7, 'SQ': 0.7, 'ES': 0.3, 'EL': 0.6}

for i, key in enumerate(labels):
    tk.Label(input_frame, text=labels[key]).grid(row=i, column=0, sticky='e')
    entries[key] = tk.Entry(input_frame)
    entries[key].insert(0, str(defaults[key]))
    entries[key].grid(row=i, column=1)

# Global canvas variable
canvas_widget = None

# Run button
def run_and_plot():
    global canvas_widget
    vals = {k: float(entries[k].get()) for k in entries}
    time, PF, SL, CL, SA, RT, PP, Lf, SL_long, PP_long = run_simulation(**vals)

    if canvas_widget:
        canvas_widget.get_tk_widget().destroy()

    fig, axs = plt.subplots(3, 2, figsize=(10, 8))
    axs[0, 0].plot(time, PF, label='PF'); axs[0, 0].plot(time, Lf, '--', label='Lf'); axs[0, 0].legend(); axs[0, 0].set_title('Physical Fatigue')
    axs[0, 1].plot(time, SL, label='SL'); axs[0, 1].plot(time, SL_long, '--', label='SL_long'); axs[0, 1].legend(); axs[0, 1].set_title('Stress Level')
    axs[1, 0].plot(time, CL); axs[1, 0].set_title('Cognitive Load')
    axs[1, 1].plot(time, SA); axs[1, 1].set_title('Situational Awareness')
    axs[2, 0].plot(time, RT); axs[2, 0].set_title('Reaction Time')
    axs[2, 1].plot(time, PP, label='PP'); axs[2, 1].plot(time, PP_long, '--', label='PP_long'); axs[2, 1].legend(); axs[2, 1].set_title('Pilot Performance')

    for ax in axs.flat:
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Value')
        ax.grid(True)

    plt.tight_layout()
    canvas_widget = FigureCanvasTkAgg(fig, master=root)
    canvas_widget.draw()
    canvas_widget.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

run_btn = tk.Button(root, text="Run Simulation", command=run_and_plot)
run_btn.pack(pady=10)

root.mainloop()