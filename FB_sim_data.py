from tt1_data_handling import TT1Machine
from EFIT import EFIT
from CC_vacuum_validator import calc_signal
from plasma_model import PlasmaModel

import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import os
import pickle
from scipy import interpolate as interp
from scipy.special import ellipk, ellipe
from scipy.constants import mu_0
from datetime import datetime
from pathlib import Path
import shutil

# --- Define computation function ---
def simulate_signal(
    solver: EFIT,
    df_params: pd.DataFrame,
) -> pd.DataFrame:
    """
    Simulate plasma-only flux loop and magnetic probe signals
    from prescribed plasma kinematics.

    Parameters
    ----------
    solver : EFIT
        Initialized EFIT object containing grid and diagnostic geometry.
    df_params : pd.DataFrame
        Must contain columns:
        ['time', 'R0', 'Z0', 'a_minor', 'Ip']

    Returns
    -------
    pd.DataFrame
        DataFrame containing time, flux loop, and bprobe signals.
    """

    plasma_model = PlasmaModel()

    result = {
        "time": [],
        **{f"GBP{i}T": [] for i in range(1, 13)},
        **{f"flux_loop{i}": [] for i in range(1, 6)},
    }

    dA = solver.grid.dr * solver.grid.dz

    for _, row in df_params.iterrows():

        Ip = row["Ip"]
        R_center = row["R0"]
        Z_center = row["Z0"]
        a_minor = row["a_minor"]

        # Plasma current density profile
        r_dist = np.sqrt(
            (solver.grid.R - R_center) ** 2
            + (solver.grid.Z - Z_center) ** 2
        )

        interior_mask = r_dist < a_minor

        J = (
            1.0
            - (r_dist / a_minor) ** 2
        ) * interior_mask

        J_scaled = plasma_model.scale_current_to_measured_Ip(
            J,
            solver.grid.dr,
            solver.grid.dz,
            Ip,
        )

        # Flux loop signals
        flux_signal = []

        for R_d, Z_d in solver.flux_pos:

            G = psi_green_matrix(
                R_d,
                Z_d,
                solver.grid,
            )

            flux_signal.append(
                np.sum(G * J_scaled * dA)
            )

        # B-probe signals
        bprobe_signal = []

        for R_d, Z_d, theta in solver.bprobe_pos:

            g_br, g_bz = b_field_green(
                solver.grid.R,
                solver.grid.Z,
                R_d,
                Z_d,
            )

            Br = np.nansum(g_br * J_scaled * dA)
            Bz = np.nansum(g_bz * J_scaled * dA)

            b_proj = (
                Br * np.cos(theta)
                - Bz * np.sin(theta)
            )

            bprobe_signal.append(b_proj)

        result["time"].append(row["time"])

        for j, signal in enumerate(flux_signal):
            result[f"flux_loop{j+1}"].append(signal)

        for j, signal in enumerate(bprobe_signal):
            result[f"GBP{j+1}T"].append(signal)

    return pd.DataFrame(result)

def b_field_green(R_s, z_s, R_d, z_d):
    """
    Vectorized computation of magnetic signal at each magnetic probes
    """

    singular = np.isclose(R_s, R_d) & np.isclose(z_s, z_d)
    axis = np.isclose(R_d, 0.0) & ~singular

    z_diff = z_d - z_s

    alpha2 = (R_s - R_d)**2 + z_diff**2
    beta2  = (R_s + R_d)**2 + z_diff**2

    k2 = 4 * R_s * R_d / beta2

    K = ellipk(k2)
    E = ellipe(k2)

    const = mu_0 / (2 * np.pi * np.sqrt(beta2))

    Gb_z = const * (
        K + E * (R_s**2 - R_d**2 - z_diff**2) / alpha2
    )

    Gb_r = const * (z_diff / R_d) * (
        -K + E * (R_s**2 + R_d**2 + z_diff**2) / alpha2
    )

    # axis correction
    Gb_r = np.where(axis, 0.0, Gb_r)

    Gb_z = np.where(
        axis,
        mu_0 * R_s**2 /
        (2 * (R_s**2 + z_diff**2)**1.5),
        Gb_z
    )

    # singularity correction
    Gb_r = np.where(singular, np.nan, Gb_r)
    Gb_z = np.where(singular, np.nan, Gb_z)

    return Gb_r, Gb_z

def psi_green_matrix(R_d, Z_d, grid):
    """
    Vectorized calculation of green matrix for poloidal flux
    """
    mu0 = 4*np.pi*1e-7
    
    R, Z = grid.R, grid.Z
    
    k2 = 4*R*R_d/((R + R_d)**2 + (Z - Z_d)**2)
    # Avoid numerical issues at k2=1
    k2 = np.clip(k2)
    k = np.sqrt(k2)
    
    term1 = mu0 * np.sqrt(R*R_d)/k
    term2 = (2-k2)*ellipk(k2) - 2*ellipe(k2)
    
    G_matrix = term1 * term2
    return G_matrix

# --- Define plotting functions ---
def plot_kinematics(df: pd.DataFrame):
    """
    create a figure of plasma's kinematics: R0, Z0, a_minor, Ip
    :param df: dataframe containing 'time' (in seconds), 'R0', 'Z0', 'a_minor', and 'Ip' columns
    :return: fig and ax of the plot
    """

    time_series = df["time"]
    R_axis, Z_axis, a_minor, Ip = [df[col] for col in ["R0", "Z0", "a_minor", "Ip"]]

    fig, ax = plt.subplots(nrows=4, ncols=1, figsize=(8,6), sharex=True)
    fig.suptitle("Simulated plasma's kinematics")

    ax[0].plot(time_series*1000.0, R_axis, "-", color = "blue", label = "EFIT")
    ax[1].plot(time_series*1000.0, Z_axis, "-", color = "blue", label = "EFIT")
    ax[2].plot(time_series*1000.0, a_minor, "-", color = "blue", label = "EFIT")
    ax[3].plot(time_series*1000.0, Ip, color = "blue", label = "EFIT")

    ax[0].set_ylabel("R_axis [m]")
    ax[1].set_ylabel("Z_axis [m]")
    ax[2].set_ylabel("a_minor [m]")
    ax[3].set_ylabel("plasma current [A]")

    plt.tight_layout()

    return fig, ax

def plot_flux(df_sim: pd.DataFrame, label):
    """
    Create a figure showing the simulated flux loop signals.

    Parameters
    ----------
    df_sim : pd.DataFrame
        DataFrame containing a 'time' column (seconds) and
        flux loop signal columns:
        ['flux_loop1', ..., 'flux_loop5'].

    Returns
    -------
    tuple
        (fig, ax) where fig is the matplotlib Figure and
        ax is the array of Axes objects.
    """

    flux_cols = [f"flux_loop{i}" for i in range(1, 6)]

    flux_ymin = df_sim[flux_cols].min().min()
    flux_ymax = df_sim[flux_cols].max().max()

    fig, ax = plt.subplots(
        nrows=len(flux_cols),
        ncols=1,
        figsize=(8, 10),
        sharex=True,
        sharey=True,
    )

    for axis, col in zip(ax, flux_cols):
        axis.plot(df_sim["time"] * 1000.0, df_sim[col], color = "blue", label = label)

        axis.set_title(col)
        axis.set_ylim(flux_ymin, flux_ymax)
        axis.set_ylabel(r"$\psi$ [Wb]")
        axis.grid(True)

    ax[-1].set_xlabel("time [ms]")

    fig.suptitle("Simulated flux loop signals")
    plt.tight_layout()

    return fig, ax

def plot_bprobe(df_sim: pd.DataFrame, label):
    """
    Create a figure showing the simulated magnetic probe signals.
    
    Parameters
    ----------
    df_sim : pd.DataFrame
        DataFrame containing a 'time' column (seconds) and
        magnetic probe signal columns:
        ['GBP1T', ..., 'GBP12T'].

    Returns
    -------
    tuple
        (fig, ax) where fig is the matplotlib Figure and
        ax is the 2D array of Axes objects.
    """

    # probe_cols = [f"GBP{i}T" for i in range(1, 13)]
    probe_cols = [col for col in df_sim.columns if 'gbp' in col.lower()]

    probe_ymin = df_sim[probe_cols].min().min()
    probe_ymax = df_sim[probe_cols].max().max()

    fig, ax = plt.subplots(
        nrows=len(probe_cols) // 2,
        ncols=2,
        figsize=(8, 20),
        sharex=True,
        sharey=True,
    )

    for axis, col in zip(ax.flatten(), probe_cols):

        axis.plot(
            df_sim["time"] * 1000.0,
            df_sim[col],
            color="blue",
            label=label
        )

        axis.set_title(col)
        axis.set_ylim(probe_ymin, probe_ymax)
        axis.grid(True)

    ax.flatten()[-1].set_xlabel("time [ms]")
    ax.flatten()[-2].set_xlabel("time [ms]")

    for axis in ax[:, 0]:
        axis.set_ylabel("Magnetic signal [T]")

    fig.suptitle("Simulated magnetic probe signals")
    plt.tight_layout()

    return fig, ax

# --- Define txt conversion functions ---
def mk_header(time: pd.Series, sim_num: int, signal_name: str):
    """
    helper function to create header of txt files in format of TT1
    """

    unit_conversion = {
        "GBPT": "T", "fluxloop": "Wb", "Ip": "A"
    }

    if signal_name not in unit_conversion: signal_unit = "NA"
    else: signal_unit = unit_conversion["".join(c for c in signal_name if c.isalpha())]

    period = (time.iloc[1] - time.iloc[0]) * 1000.0
    create_time = datetime.now().strftime("%Y/%m/%d %H:%M:%S")

    samples = time.shape[0]

    header = f"""DataBase = TT1
ShotNo = {'sim' + str(sim_num)}
SignalName = {signal_name}
SignalUnit = {signal_unit}
TriggerTime = 0.000000 ms
Period = {period:.6f} ms
CreateTime = {create_time}
Samples = {samples}
"""
    return header

def save_txt_signal(time: pd.Series, signal: pd.Series, sim_num, signal_name, txt_path):
    header = mk_header(time, sim_num, signal_name)

    with open(txt_path, "w") as f:
        f.write(header)

        for t, y in zip(time, signal):
            f.write(f"{t*1000.0:.6f}  {y:.6f}\n")
    
    return
    
if __name__ == "__main__":
    # region Instantiate EFIT
    tt1 = TT1Machine(shot=shot_number, run=run_number)
    solver = EFIT(tt1, flux_loop_indices=loop_indices, probe_indices=bprobe_indices)

    # endregion

    # region Load Precomputed Green Matrix

    with open(os.path.join("G_coils_matrix", f"{shot_number}.pkl"), "rb") as f:
        solver.G_coils_matrix = pickle.load(f)

    solver._cal_G_flux()
    solver._cal_G_bprobe()

    # endregion

    # region Save Plasma Kinematics

    fig_param, ax_param = plot_kinematics(df_params)
    fig_param.savefig(os.path.join(save_path, "DefinedParameters"))
    plt.close()
    # endregion

    # region Compute signal
    signal_order = [f"GBP{i}T" for i in range(1,13)] + [f"flux_loop{i}" for i in range(1,6)]
    columns_order = ["time", "Ip", "R0", "Z0", "a_minor"] + signal_order

    df_sim = df_params.combine_first(simulate_signal(solver, df_params))[columns_order]

    # endregion

    # region signal plotting
    fig_flux, ax_flux = plot_flux(df_sim, label='sim')
    fig_flux.savefig(os.path.join(save_path, "fluxSim"))
    plt.close()

    fig_bprobe, ax_bprobe = plot_bprobe(df_sim, label='sim')
    fig_bprobe.savefig(os.path.join(save_path, "bprobeSim"))
    plt.close()
    # endregion

    # region compare to the Toroidal Filament Model (TFM)

    # load TFM data
    df_tfm = pd.read_csv(tfm_path)

    # region compare defined parameters
    fig_param, ax_param = plot_kinematics(df_params)

    ax_param[0].plot(df_tfm["Time step"]*1000.0, df_tfm["R0"], color = "red", label = "defined TFM", ls = "--")
    ax_param[1].plot(df_tfm["Time step"]*1000.0, df_tfm["Z0"], color = "red", label = "defined TFM", ls = "--")
    ax_param[-1].plot(df_tfm["Time step"]*1000.0, df_tfm["Ip"], color = "red", label="defined TFM", ls = "--")

    for ax in ax_param: ax.legend()

    fig_param.suptitle("Defined plasma's kinematics for EFIT and TFM")
    fig_param.savefig(os.path.join(save_path, "paramCompare"))
    # endregion

    # region compare GBPT signal
    probe_cols = [f"GBP{i}T" for i in range(1, 13)]

    fig_bprobe, ax_bprobe = plot_bprobe(df_sim, label='sim')
    for ax, col in zip(ax_bprobe.flatten(), probe_cols): #assume matching columns name between EFIT and TFM

        ax.plot(df_tfm["Time step"]*1000.0, df_tfm[col], color = "red", label = "TFM", ls = "--")

        ax.set_title(col)
        ax.grid()
        ax.legend()

    # remove duplicate legends
    for ax in ax_bprobe.flatten():
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())

    fig_bprobe.suptitle("")
    plt.tight_layout()
    fig_bprobe.savefig(os.path.join(save_path, "bprobeCompare"))
    # endregion

    # endregion

    # region convert to txt

    # region plasma signal
    dir_path = os.path.join(Path.home(), 'public', 'tt1db_raw_exp', str(sim_num))
    os.makedirs(dir_path, exist_ok=True)

    name_conversion = {
        **{f'GBP{i}T': f'GBP{i}T' for i in range(1,13)},
        'flux_loop1':"F1",
        'flux_loop2':"F4",
        'flux_loop3':"F3",
        'flux_loop4':"F0",
        'flux_loop5':"F2",
        'Ip': 'IP1'
    }
    for signal_name in signal_order + ["Ip"]:
        txt_path = os.path.join(dir_path, name_conversion[signal_name] + '.txt')
        save_txt_signal(
            time = df_sim["time"],
            signal=df_sim[signal_name],
            sim_num=sim_num, 
            signal_name=signal_name,
            txt_path=txt_path
            )

    shutil.copy2(os.path.join(dir_path,"IP1.txt"), os.path.join(dir_path,"IP2.txt"))
    # endregion

    # region other signal
    ref_dir = os.path.join(Path.home(), 'public', 'tt1db_raw_exp', '1641')

    for file in os.listdir(ref_dir):
        if file in os.listdir(dir_path): continue

        txt_path = os.path.join(dir_path, file)

        signal_dummy = np.zeros_like(df_sim["time"])

        save_txt_signal(
            time = df_sim["time"],
            signal=signal_dummy,
            sim_num=sim_num, 
            signal_name=file.split(".")[0],
            txt_path=txt_path
            )
    # endregion

    # endregion

if __name__ == '__main__':

    # --- Define simulation parameters ---

    # compare simulation to TFM or not
    compare_TFM = False
    tfm_path = 'tfm_df.csv'

    # define shot and run number
    shot_number, run_number = 1641, 1003

    # defined indices of tangential probe and flux loop  to use
    bprobe_indices = list(range(12))
    loop_indices = list(range(5))

    # deine discrete time points to do simulation (in seconds)
    time_series = pd.Series(np.linspace(0, 440, 200) / 1000.0)

    # define simulation number
    sim_num = 2
    save_path = os.path.join('exp_data', 'sim', str(sim_num))
    os.makedirs(name=save_path, exist_ok=False)

    # --- Define plasma kinematics ---

    Ip = np.ones_like(time_series) * 100000.0

    R_axis = (
        0.1* np.sin(
            2 * np.pi * (time_series)
            / (time_series.iloc[-1])
        ) + 0.65
    )

    Z_axis = -1 * (
        0.1 * np.sin(
            1.5 * np.pi * (time_series)
            / (time_series.iloc[-1])
        )
    )

    a_minor = np.ones_like(time_series) * 0.12

    # combine kinematics data into dataframe
    df_params = pd.DataFrame(data={
        "time": time_series, "R0": R_axis, "Z0":Z_axis, "a_minor":a_minor, "Ip": Ip
    })
