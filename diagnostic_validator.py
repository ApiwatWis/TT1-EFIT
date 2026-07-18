"""
Create figures to compare simulated and measured diagnostics signal.
The figures are used to determine appropiate diagnostics for EFIT
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import os
from scipy.interpolate import interp1d

from data_io.tt1_data_handling import TT1Machine
from core.green_matrix import GreenMatrixGenerator
from core.equilibrium_grid import EquilibriumGrid
from reconstruction.plasma_model import PlasmaModel, optimize_plasma_parameters
from core.EFIT import EFIT

color_cycle = ['k', 'r', 'b', 'g', 'c', 'm', 'y']  # black, red, blue, green, cyan, magenta, yellow

# --- Setup shot parameters ---
num_loops = 5
num_bprobe = 12
num_step = 50 # number of time step points to consider

shot_lst = [
    # int(num)
    # for num in os.listdir(
    #     os.path.join(os.path.expanduser('~'), 'public', 'tt1db_raw_exp')
    # )
    # if not any(c.isalpha() for c in num)
    4045,4046,4047,4048,4049,4050,4051,4052
]

def calc_discharge(
    time_series: np.ndarray,
    plasma_current: np.ndarray,
    discharge_current: float = 2000,
) -> float:
    """
    Return the first time at which plasma_current reaches discharge_current.
    Uses local linear interpolation between the two bracketing samples.
    """
    assert len(time_series) == len(plasma_current), \
        "Unmatched shape between time_series and plasma_current arrays"

    for i in range(1, len(plasma_current)):
        if plasma_current[i] >= discharge_current:
            # Threshold reached exactly
            if plasma_current[i] == discharge_current:
                return float(time_series[i])

            # Interpolate if the previous sample is below the threshold
            if plasma_current[i - 1] < discharge_current:
                t0, t1 = time_series[i - 1], time_series[i]
                i0, i1 = plasma_current[i - 1], plasma_current[i]

                return float(
                    t0 + (discharge_current - i0) * (t1 - t0) / (i1 - i0)
                )

            # Already above threshold (e.g. starts above)
            return float(time_series[i])

    print("No plasma discharge")
    return float(time_series[-1])

def calc_signal(time_series:np.ndarray, solver:EFIT):
    # dictionary to store result
    result = {
        **{f"GBP{i}T": [] for i in range(1,12+1)},
        **{f"flux_loop{i}": [] for i in range(1,5+1)},
    }

    for time in tqdm(time_series, desc="Simulating signals:"):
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

    return pd.DataFrame({
        "time": time_series,
        **result
    })

if __name__ == "__main__":
    import pickle
    import shutil

    for shot_number in shot_lst:
        # region setup

        print(f"\033[92mSimulating shot {shot_number}:\033[0m")    
        run_number = 1003
        tt1 = TT1Machine(shot=shot_number, run=run_number)

        flux_loop_indices = list(range(0,num_loops))
        bprobe_indices = list(range(0,num_bprobe))

        solver = EFIT(tt1)
        with open("G_coils_matrix/1641.pkl", "rb") as f:
            solver.G_coils_matrix = pickle.load(f)

        # setup path to save results
        save_path = os.path.join("mulfunctionAnalysis0", str(shot_number))
        # Remove any existing results
        if os.path.exists(save_path):
            shutil.rmtree(save_path)

        # Create a fresh directory
        os.makedirs(save_path)

        # limiting x axis parameters
        x_min, x_max = 0.0, calc_discharge(tt1.magnetics.ip[0].time, tt1.magnetics.ip[0].data) * 1000.0

        # endregion

        # region --- Visualize raw experimental data ---
        solver.tt1.plot_signals(show_plot=False)
        plt.savefig(os.path.join(save_path, "rawData"))
        # endregion

        # region --- Extract measurement data ---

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
        # endregion

        # -------------------------------------------------------------------------
        # region Restrict all analysis to the plasma discharge interval
        # -------------------------------------------------------------------------
        fig = solver.tt1.plot_active_coils(show_plot=False)
        fig.savefig(os.path.join(save_path, 'active_coils'))

        # -------------------------------------------------------------------------
        # region Restrict all analysis to the plasma discharge interval
        # -------------------------------------------------------------------------

        # Keep only measurements up to the discharge time
        df_flux = (
            df_flux[df_flux["time"] <= x_max]
            .reset_index(drop=True)
        )

        df_bprobe = (
            df_bprobe[df_bprobe["time"] <= x_max]
            .reset_index(drop=True)
        )

        # Use experimental time stepping for simulation
        step = max(1, len(df_bprobe) // num_step)

        time_series = (
            df_bprobe["time"]
            .iloc[::step]
            .to_numpy()
            / 1000.0          # convert ms -> s
        )

        df_calc = calc_signal(time_series, solver)
        # endregion

        # region --- Flux loop validator plots ---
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
        # endregion

        # region --- Magnetic probe validator plots ---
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

        plt.savefig(os.path.join(save_path, "poloidal_signal"))
        # endregion

        # region --- Toroidal Magnetic probe validator plots ---
        # fig, axes = plt.subplots(nrows=6, ncols=2, figsize=(12,20))
        # axes = axes.flatten()

        # sim_time = df_calc['time']
        # for i in range(num_bprobe):
        #     ax = axes[i]

        #     col = df_bprobe.columns[i+1]

        #     # plot measurement data
        #     ax.plot(
        #         tt1.magnetics.b_field_pol_probe[i].measure.time * 1000.0,
        #         tt1.magnetics.b_field_pol_probe[i].measure.data, 
        #         label=f"Measured Probe {i}",
        #         color=color_cycle[i % len(color_cycle)]
        #         )
            
        #     mask = sim_time <= x_max

        #     ax.plot(
        #         sim_time[mask],
        #         df_calc[f'GBP{i+1}T'][mask],
        #         label=f"Measured Probe {i}",
        #         color=color_cycle[i % len(color_cycle)]
        #     )

        #     ax.set_xlim(x_min, x_max)
        #     ax.set_xlabel('Time (ms)')
        #     ax.set_ylabel('Magnetic signal (Tesla)')
        #     ax.set_title(f'GBP{i+1}N')
        #     ax.legend(frameon=False, loc = "lower left")
        #     ax.grid(True)


        # # Add a single main title for the entire figure
        # plt.suptitle(f'Shot {tt1.shot}, Run {tt1.run}: Comparison of Measured and Simulated Magnetic Signals', fontsize=16)

        # # Automatically adjust spacing to prevent overlapping labels
        # plt.tight_layout()
        # plt.subplots_adjust(top=0.96)

        # plt.savefig(os.path.join(save_path, "toroidal_signal"))
        # endregion

        # region --- Calculation of MSE ---
        step_flux = max(1, len(df_flux) // num_step)
        step_bprobe = max(1, len(df_bprobe) // num_step)

        df_flux_trim = (
            df_flux.iloc[::step_flux]
            .reset_index(drop=True)
        )

        df_bprobe_trim = (
            df_bprobe.iloc[::step_bprobe]
            .reset_index(drop=True)
        )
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

        ax[0].axhline(1e-5, ls='--', color='red')
        ax[1].axhline(1e-5, ls='--', color='red')

        fig.suptitle(f"Residual comparing simulation and experimental measurement \n {shot_number=}, {run_number=}")

        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "residual"))
        # endregion

        # region --- determine contribution of hdf coils ---
        def match_alphabet(s1:str, s2:str):
            alpha1 = "".join(char for char in s1 if char.isalpha())
            alpha2 = "".join(char for char in s2 if char.isalpha())

            return alpha1 == alpha2

        def cal_loop_contribution(time:float, solver:EFIT, coil_type:str):
            """
            Calculate the cotribution to the flux loops signal from all coils belonging to 'coil_type'
            """

            if solver._current_time != time: solver.update_params(new_time=time)

            vac_loops = np.zeros(num_loops)
            for k, (R_d, Z_d) in enumerate(solver.flux_pos):
                for pf_i, coil in enumerate(solver.tt1.pf_active.coil):

                    if not match_alphabet(coil_type, str(coil.name)): continue

                    I_s = solver.snapshot['pf_currents'][pf_i]
                    turns = coil.turns

                    for elem in coil.element:
                        vac_loops[k] += solver.gm.psi_green(elem.r, elem.z, R_d, Z_d) * turns
            
            return vac_loops

        def cal_bprobe_contribution(time:float, solver:EFIT, coil_type:str):
            """
            Calculate the cotribution to the bprobe signal from all coils belonging to 'coil_type'
            """

            if solver._current_time != time: solver.update_params(new_time=time)

            vac_bprobe = np.zeros(len(bprobe_indices))
            for k, (R_d, Z_d, theta) in enumerate(solver.bprobe_pos):
                for pf_i, coil in enumerate(solver.tt1.pf_active.coil):

                    if not match_alphabet(coil_type, str(coil.name)): continue

                    I_s = solver.snapshot['pf_currents'][pf_i]
                    turns = coil.turns

                    for elem in coil.element:
                        g_br, g_bz = solver.gm.b_field_green(elem.r, elem.z, R_d, Z_d)
                        b_proj = (g_br * np.cos(theta)) - (g_bz * np.sin(theta))
                        vac_bprobe[k] += b_proj * I_s * turns
                
            return vac_bprobe
        
        # --- determine contribution of hdf coils ---
        # df_hdf = pd.DataFrame(columns = df_calc.columns)

        # target_coil_type = "hdf"

        # for time in tqdm(df_calc["time"]):
        #     loop_signal = cal_loop_contribution(time=time, solver=solver, coil_type=target_coil_type)
        #     bprope_signal = cal_bprobe_contribution(time=time, solver=solver, coil_type=target_coil_type)

        #     new_row = np.concatenate([
        #         bprope_signal,
        #         loop_signal,
        #         np.array([time]),
        #         ])

        #     df_hdf.loc[len(df_hdf)] = new_row

        # df_exclude_hdf = df_calc - df_hdf
        # df_exclude_hdf["time"] = df_calc["time"]

        # # difference between signal with hdf and without hdf
        # df_diff = (df_calc - df_exclude_hdf)
        # df_diff["time"]= df_calc["time"]

        # # keep only specific time interval where hdf turns on
        # hdf_current = np.abs(solver.tt1.pf_active.coil[-1].current.data)
        # hdf_time = solver.tt1.pf_active.coil[-1].current.time

        # try:
        #     start_time = hdf_time[np.where(hdf_current > 2)[0][0]] #use 2 ampere as threshold
        #     df_diff = df_diff[df_diff["time"] >= start_time]

        #     fig, ax = plt.subplots(nrows=2, figsize = (10,12))

        #     probe_columns = [col for col in df_diff.columns if ((col != "time") and "GBP" in col)]
        #     loop_columns = [col for col in df_diff.columns if ((col != "time") and "loop" in col)]

        #     ax[0].violinplot([df_diff[col] for col in probe_columns])
        #     ax[0].set_xticks(range(1, len(probe_columns) + 1))
        #     ax[0].set_xticklabels(probe_columns, rotation=90)
        #     ax[0].set_title("Tangential magnetic probes")
        #     ax[0].set_ylabel("Magnetic signal residual [T]")

        #     ax[1].violinplot([df_diff[col] for col in loop_columns])
        #     ax[1].set_xticks(range(1, len(loop_columns) + 1))
        #     ax[1].set_xticklabels(loop_columns, rotation=90)
        #     ax[1].set_title("Flux loops")
        #     ax[1].set_ylabel("Flux residual [Weber]")

        #     fig.suptitle("Signal comparison with and without HDF coils")
        #     plt.tight_layout()
        #     fig.savefig(os.path.join(save_path, 'hdfContribution'))
        
        # except IndexError:
        #     print(f"HDF unused in {shot_number=}, skipping to next shot")
        # endregion
        print(f"\033[92mShot {shot_number} complete. Saving to {save_path}\033[0m")
