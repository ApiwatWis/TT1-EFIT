import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import os

from tt1_data_handling import TT1Machine
from green_matrix import GreenMatrixGenerator
from equilibrium_grid import EquilibriumGrid
from plasma_model import PlasmaModel, optimize_plasma_parameters
from EFIT import EFIT

color_cycle = ['k', 'r', 'b', 'g', 'c', 'm', 'y']  # black, red, blue, green, cyan, magenta, yellow

# --- Setup shot parameters ---
num_loops = 5
num_bprobe = 12
num_step = 50 # number of time step points to consider

shot_lst = [int(num) for num in os.listdir("./exp_data") if ".txt" not in num]

for shot_number in shot_lst:
    print(f"\033[92mSimulating shot {shot_number}:\033[0m")    
    run_number = 1003
    tt1 = TT1Machine(shot=shot_number, run=run_number)

    flux_loop_indices = list(range(0,num_loops))
    bprobe_indices = list(range(0,num_bprobe))

    solver = EFIT(tt1, flux_loop_indices=flux_loop_indices, probe_indices=bprobe_indices)
    solver._cal_G_coils_matrix()

    # setup path to save results
    save_path = os.path.join("mulfunctionAnalysis0", str(shot_number))
    os.makedirs(save_path, exist_ok=True)

    # limiting plot parameters
    x_min, x_max = None, None

    # --- Visualize raw experimental data ---
    solver.tt1.plot_signals(show_plot=False)
    plt.savefig(os.path.join(save_path, "rawData"))


    # --- Extract measurement data ---

    # extract flux loop measurement data
    flux_meas = {
        "time": tt1.magnetics.flux_loop[0].measure.time*1000.0
    }

    for i in range(num_loops):
        flux_loop = tt1.magnetics.flux_loop[i].measure
        if len(flux_loop.data) > 0:
            flux_meas[str(tt1.magnetics.flux_loop[i].identifier)] = flux_loop.data

    df_flux = pd.DataFrame(flux_meas)

    # extract bprobe measurement data
    bprobe_meas = {
        "time": tt1.magnetics.b_field_pol_probe[0].measure.time*1000.0
    }

    for i in range(num_bprobe):
        probe = tt1.magnetics.b_field_pol_probe[i].measure
        if len(probe.data) > 0:
            bprobe_meas[str(tt1.magnetics.b_field_pol_probe[i].identifier)] = probe.data

    df_bprobe = pd.DataFrame(bprobe_meas)


    # --- Use experimental time stepping for simulation ---
    time_series = df_bprobe["time"][::(df_bprobe.shape[0] // num_step)] / 1000.0

    def calc_signal():
        # dictionary to store result
        result = {
            **{f"GBP{i}T": [] for i in range(1,12+1)},
            **{f"flux_loop{i}": [] for i in range(1,5+1)},
        }

        for row, time in enumerate(tqdm(time_series, desc="Simulating signals:")):
            # update time parmeter of solver
            solver.update_params(new_time = time)

            # calculate signal at tangential probes
            bprobe_signal = solver._cal_bprboe()

            # calculate signal at flux lops
            flux_loop_signal = solver._cal_vacuum_flux_at_loop()

            # record magnetic probe result
            for i in range(len(bprobe_signal)):
                result[f"GBP{i+1}T"].append(bprobe_signal[i])

            # record flux loop result
            for i in range(len(flux_loop_signal)):
                result[f"flux_loop{i+1}"].append(flux_loop_signal[i])
            
        return pd.DataFrame(result)

    df_calc = calc_signal()


    # --- Flux loop validator plots ---
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12,12))
    axes = axes.flatten()

    for i in range(num_loops):
        ax = axes[i]

        col = df_flux.columns[i+1] # plus 1 to skip time column
        meas_data = df_flux[col]

        # plot measurement data
        ax.plot(
            df_flux["time"], meas_data, label=f"Measured Flux Loop {i}",
            color=color_cycle[i % len(color_cycle)]
            )
        
        # plot calculated data
        ax.plot(
            time_series * 1000.0, df_calc[f"flux_loop{i+1}"], label=f"Sim Flux Loop {i} (with toroidal)", marker = "^",
            linestyle='--', color=color_cycle[i % len(color_cycle)]
            )

        ax.set_xlim(x_min, x_max)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Flux (Weber)')
        ax.set_title(f'Flux Loop {i}')
        ax.legend(frameon=False)
        ax.grid(True)

    axes[5].set_visible(False)

    plt.suptitle(f'Shot {tt1.shot}, Run {tt1.run}: Comparison of Measured and Simulated Flux Loop Signals', fontsize=16)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "flux_loops"))


    # --- Magnetic probe validator plots ---
    fig, axes = plt.subplots(nrows=6, ncols=2, figsize=(12,20))
    axes = axes.flatten()

    for i in range(num_bprobe):
        ax = axes[i]

        col = df_bprobe.columns[i+1]
        meas_data = df_bprobe[col]

        # plot measurement data
        ax.plot(
            df_bprobe["time"], meas_data, label=f"Measured Probe {i}",
            color=color_cycle[i % len(color_cycle)]
            )
        
        ax.plot(
            time_series * 1000.0, df_calc[f"GBP{i+1}T"], label=f"Sim Probe {i} (with toroidal)", marker = "^",
            linestyle='--', color=color_cycle[i % len(color_cycle)]
            )

        ax.set_xlim(x_min, x_max)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Magnetic signal (Tesla)')
        ax.set_title(f'GBP{i+1}T')
        ax.legend(frameon=False, loc = "lower left")
        ax.grid(True)


    # Add a single main title for the entire figure
    plt.suptitle(f'Shot {tt1.shot}, Run {tt1.run}: Comparison of Measured and Simulated Magnetic Signals', fontsize=16)

    # Automatically adjust spacing to prevent overlapping labels
    plt.tight_layout()
    plt.subplots_adjust(top=0.96)

    plt.savefig(os.path.join(save_path, "tangential_probes"))


    # --- Calculation of MSE ---

    df_flux_trim = df_flux.iloc[::(df_flux.shape[0] // num_step)]
    df_bprobe_trim = df_bprobe.iloc[::(df_flux.shape[0] // num_step)]

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(8,6))

    # flux loops mean residual square
    flux_res = [None] * num_loops
    flux_label = [None] * num_loops

    for i in range(num_loops):
        label = f"flux_loop{i+1}"
        meas_flux = df_flux_trim.iloc[:, i + 1] # plus 1 to skip time column
        calc_flux = df_calc[label]

        flux_mean_res2 = np.mean((meas_flux.values - calc_flux.values)**2)

        flux_res[i] = flux_mean_res2
        flux_label[i] = label

    # tangential probes mean residual suqare
    bprobe_res = [None] * num_bprobe
    bprobe_label = [None] * num_bprobe

    for i in range(num_bprobe):
        label = f"GBP{i+1}T"
        meas_bprobe = df_bprobe_trim[f"gbp{i+1}t"]
        calc_bprobe = df_calc[label]

        bprobe_mean_res2 = np.mean((meas_bprobe.values - calc_bprobe.values)**2)

        bprobe_res[i] = bprobe_mean_res2
        bprobe_label[i] = label

    # craete bar plots
    ax[0].bar(x=flux_label,height=flux_res)
    ax[1].bar(x=bprobe_label, height=bprobe_res)

    ax[0].tick_params(axis='x', labelrotation=45)
    ax[1].tick_params(axis='x', labelrotation=45)

    ax[0].set_ylabel("Mean squared residual of \n flux loops")
    ax[1].set_ylabel("Mean squared residual of \n magnetic probes")

    ax[0].set_yscale("log")
    ax[1].set_yscale("log")

    fig.suptitle(f"Residual comparing simulation and experimental measurement \n {shot_number=}, {run_number=}")

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "residual"))
    
    print(f"\033[92mShot {shot_number} complete. Saving to {save_path}\033[0m")
