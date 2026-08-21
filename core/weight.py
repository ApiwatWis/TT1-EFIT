"""
This file contain functions use to automatically calculate
sigma used to weights each diagnostics in Picard Optimization
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_io.tt1_data_handling import TT1Machine
from core.EFIT import EFIT

from matplotlib import pyplot as plt
from tqdm import tqdm
import numpy as np

num_diagnostics = 30 # 5 flux loops + 12 GBPT + 1 IP

def _sim_signal(solver:EFIT):

    flux_loop_sim = solver._cal_vacuum_flux_at_loop()
    tangent_sim = solver._cal_bprboe(projection='GBPT')
    normal_sim = solver._cal_bprboe(projection='GBPN')
    Ip_sim = np.array([0.0]) # pre-discharge should have no Ip

    return np.concatenate((flux_loop_sim, tangent_sim, normal_sim, Ip_sim))

def _load_signal(solver:EFIT):

    flux_signal = np.asarray(solver.snapshot['flux_loops'][:5])
    tangent_signal = np.asarray(solver.snapshot['b_tangential'])
    normal_signal = np.asarray(solver.snapshot['b_normal'])
    Ip_signal = np.array([solver.snapshot["Ip"][0]])

    return np.concatenate((flux_signal, tangent_signal, normal_signal, Ip_signal))
    
def _calc_residual(time_series: np.ndarray, solver:EFIT):
    """
    
    :param time_series: numpy array of time steps in seconds
    """

    # create empty arry to store result
    sim = np.empty(shape=(len(time_series), num_diagnostics))
    exp_data = np.empty_like(sim)

    for idx in tqdm(range(len(time_series)), desc="Calculating pre-discharge residual"):
        time = time_series[idx]
        solver.update_params(new_time = time)

        sim[idx] = _sim_signal(solver)
        exp_data[idx] = _load_signal(solver)

    residual = sim - exp_data
    return residual, sim, exp_data

def _detrend(x,y):
    A = np.column_stack([x, np.ones(len(x))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef

def calc_sigma(time_series: np.ndarray, solver:EFIT):
    residual, sim, exp_data = _calc_residual(time_series, solver)

    sigma = np.empty(num_diagnostics)
    for j in range(num_diagnostics):
        sigma[j] = np.std(_detrend(time_series, residual[:,j]))

    # TODO: prevent hard-coding
    sigma_flux = sigma[:5]        # indices 0–4      → 5
    sigma_tangent = sigma[5:17]   # indices 5–16     → 12
    sigma_normal = sigma[17:29]   # indices 17–28    → 12
    sigma_Ip = sigma[29]          # index 29         → 1
    return (sigma_flux, sigma_tangent, sigma_normal, sigma_Ip), sim, exp_data


if __name__ == "__main__":
    shot_number, run_number = 1641, 1003
    tt1 = TT1Machine(shot=shot_number,run=run_number)
    solver = EFIT(tt1)

    with open("core/computed_green/G_coils_matrix/1641_64x64.pkl", "rb") as f:
        solver.G_coils_matrix = pickle.load(f)

    discharge_time = solver.tt1.get_discharge_time()

    time_series = np.linspace(0,discharge_time[0],20)
    sigma, sim, exp_data = calc_sigma(time_series, solver)

    fig, axs = plt.subplots(nrows=3,ncols=1)

    flux_label = [f'flux_loop{i+1}' for i in range(5)]
    tangent_label = [f'GBP{i+1}T' for i in range(12)]
    normal_label = [f'GBP{i+1}N' for i in range(12)]
    axs[0].bar(flux_label, height=sigma[0])
    axs[1].bar(tangent_label, height=sigma[1])
    axs[2].bar(normal_label, height=sigma[2])

    for ax in axs:
        ax.set_yscale('log')
        ax.tick_params(axis='x', labelrotation=45)

    axs[0].set_ylabel("Mean squared residual of \n flux loops")
    axs[1].set_ylabel("Mean squared residual of \n GBPT")
    axs[2].set_ylabel("Mean squared residual of \n GBPN")

    fig.suptitle(f"Residual comparing simulation and experimental measurement \n {shot_number=}, {run_number=}")
    plt.show()
