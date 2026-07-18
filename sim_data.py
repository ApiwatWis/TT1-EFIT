"""
Simulate synthetic diagnostics data for EFIT
"""

from data_io.tt1_data_handling import TT1Machine
from core.EFIT import EFIT
from diagnostic_validator import calc_signal
from reconstruction.plasma_model import PlasmaModel
from core.green_matrix import b_field_green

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
import subprocess
from tqdm import tqdm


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
        **{f"flux_loop{i}": [] for i in range(5)},
    }

    dA = solver.grid.dr * solver.grid.dz

    for _, row in tqdm(df_params.iterrows(), total=len(df_params), desc="Simulating signal"):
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

        g_flux = solver._cal_G_flux()
        for g in g_flux: flux_signal.append(np.sum(g*J_scaled*dA))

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
            result[f"flux_loop{j}"].append(signal)

        for j, signal in enumerate(bprobe_signal):
            result[f"GBP{j+1}T"].append(signal)

    return pd.DataFrame(result)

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

    flux_cols = [f"flux_loop{i}" for i in range(5)]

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
        nrows=len(probe_cols) // 4,
        ncols=4,
        figsize=(18, 8),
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
    
# --- convert to IMAS and add data to exp_data directory ---

import os
import shutil
import subprocess


def cvt_IMAS(
    output_path,
    shot,
    mapping_path,
    run=1003,
    reference_shot=969,
    reference_run=1004,
    public_root=os.path.join(os.path.expanduser("~"), "public"),
):
    """
    Convert an existing TT1 experimental shot into an IMAS database.

    Parameters
    ----------
    output_path : str
        Directory where the final IMAS shot directory will be copied.
    shot : int
        Shot number.
    run : int, optional
        Run number (default: 1003).
    reference_shot : int, optional
        Reference shot containing the machine configuration.
    reference_run : int, optional
        Reference run containing the machine configuration.
    public_root : str, optional
        Root directory containing the IMAS database.

    Returns
    -------
    str
        Path to the copied IMAS directory.
    """

    # ------------------------------------------------------------------
    # Step 1: Create TT1_MD directory from the reference run
    # ------------------------------------------------------------------
    ref_run_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1_MD",
        "4",
        str(reference_shot),
        str(reference_run),
    )

    dst_run_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1_MD",
        "4",
        str(shot),
        str(reference_run),
    )

    if not os.path.isdir(ref_run_dir):
        raise FileNotFoundError(f"Reference directory not found:\n{ref_run_dir}")

    print("Copying reference IMAS directory...")

    shutil.copytree(
        ref_run_dir,
        dst_run_dir,
        dirs_exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Run mapping script
    # ------------------------------------------------------------------
    print("Converting to .h5")

    subprocess.run(
        [
            "python",
            mapping_path,
            "--shots",
            str(shot),
        ],
        check=True,
    )

    # ------------------------------------------------------------------
    # Step 3: Copy final TT1 output
    # ------------------------------------------------------------------
    final_shot_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1",
        "4",
        str(shot),
    )

    if not os.path.exists(final_shot_dir):
        raise FileNotFoundError(
            f"Expected IMAS output not found:\n{final_shot_dir}"
        )

    os.makedirs(output_path, exist_ok=True)

    dst_output = os.path.join(output_path)

    print("Copying final IMAS structure...")

    shutil.copytree(
        final_shot_dir,
        dst_output,
        dirs_exist_ok=True,
    )

    print("Done.")

    print("IMAS data saved to ", dst_output)

    return dst_output

if __name__ == "__main__":

   # region --- Define simulation parameters ---

    # # compare simulation to TFM or not
    # compare_TFM = False
    # tfm_path = 'tfm_df.csv'

    # define shot and run number
    shot_number, run_number = 1641, 1003

    # defined indices of tangential probe and flux loop  to use
    bprobe_indices = list(range(12))
    loop_indices = list(range(5))

    # deine discrete time points to do simulation (in seconds)
    time_series = pd.Series(np.linspace(0, 440, 200) / 1000.0)

    # define simulation number
    sim_num = 9
    save_path = os.path.join('exp_data', 'sim', str(sim_num))
    os.makedirs(name=save_path, exist_ok=True)

    # --- Define plasma kinematics ---

    Ip = np.ones_like(time_series) * 100000.0

    R_axis = (
        0.1* np.sin(
            2 * np.pi * (time_series)
            / (time_series.iloc[-1])
        ) + 0.65
    )

    Z_axis = 1 * (
        -1e-3 * np.sin(
            1.5 * np.pi * (time_series)
            / (time_series.iloc[-1])
        )
    )

    a_minor = np.ones_like(time_series) * 0.12

    # combine kinematics data into dataframe
    df_params = pd.DataFrame(data={
        "time": time_series, "R0": R_axis, "Z0":Z_axis, "a_minor":a_minor, "Ip": Ip
    })
    # endregion

    # region Instantiate EFIT
    tt1 = TT1Machine(shot=shot_number, run=run_number)
    solver = EFIT(tt1)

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
    signal_order = [f"GBP{i}T" for i in range(1,13)] + [f"flux_loop{i}" for i in range(5)]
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

    # region convert to txt

    # region plasma signal
    dir_path = os.path.join(Path.home(), 'public', 'tt1db_raw_exp', str(sim_num))
    os.makedirs(dir_path, exist_ok=True)

    name_conversion = {
        **{f'GBP{i}T': f'GBP{i}T' for i in range(1,13)},
        'flux_loop0':"F0",
        'flux_loop1':"F1",
        'flux_loop2':"F2",
        'flux_loop3':"F3",
        'flux_loop4':"F4",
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

    # region convert to IMAS
    mapping_path = os.path.join(
        os.path.expanduser("~"), 
        "Projects", "TT1", "TT1-IMAS-Mapping", "mapping", "AB_MapExpData.py"
    )
    cvt_IMAS(
        output_path=os.path.join('exp_data', str(sim_num)),
        shot = sim_num,
        mapping_path=mapping_path,
    )

    # region compare IMAS data to original data

    tt1 = TT1Machine(shot=sim_num, run=1003)
    tt1.load_discharge()

    # flux loop signal
    fig, axs = plt.subplots(5,1)
    for i, ax in enumerate(axs):
        ax.plot(df_sim['time'], df_sim[f'flux_loop{i}'], label='raw')

        time_imas = tt1.magnetics.flux_loop[i].measure.time
        data_imas = tt1.magnetics.flux_loop[i].measure.data

        ax.plot(time_imas, data_imas, label='imas')

    plt.show()
    fig.clf()

    # magnetic probe signal
    fig, axs = plt.subplots(12,1)
    for i, ax in enumerate(axs):
        ax.plot(df_sim['time'], df_sim[f'GBP{i+1}T'], label = 'raw')

        time_imas = tt1.magnetics.b_field_pol_probe[i].measure.time
        data_imas = tt1.magnetics.b_field_pol_probe[i].measure.data

        ax.plot(time_imas, data_imas, label='imas')

    plt.show()
    fig.clf()
    # endregion
    # endregion