"""
This file contain functions use to automatically calculate
sigma used to weights each diagnostics in Picard Optimization
"""
import pickle
import os
import sys
from pathlib import Path
from scipy.stats import hmean, gmean

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_io.tt1_data_handling import TT1Machine

from matplotlib import pyplot as plt
from tqdm import tqdm
import numpy as np

num_diagnostics = 30 # 5 flux loops + 12 GBPT + 1 IP

def _sim_signal(solver):
    # solver psi = -psi_pf/2pi, so negate to compare with the measured flux loops
    flux_loop_sim = -solver.cal_psi_pf_loops()
    tangent_sim = solver._cal_b_pf_bprobe(projection='GBPT')
    normal_sim = solver._cal_b_pf_bprobe(projection='GBPN')
    Ip_sim = np.array([0.0])
    return np.concatenate((flux_loop_sim, tangent_sim, normal_sim, Ip_sim))

def _load_signal(solver):

    flux_signal = np.asarray(solver.snapshot['flux_loops'][:5])
    tangent_signal = np.asarray(solver.snapshot['b_tangential'])
    normal_signal = np.asarray(solver.snapshot['b_normal'])
    Ip_signal = np.array([solver.snapshot["Ip"][0]])

    return np.concatenate((flux_signal, tangent_signal, normal_signal, Ip_signal))
    
def _calc_residual(time_series: np.ndarray, solver):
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

def _plot_sim_vs_exp(time_series, sim, exp_data, save_dir=None):
    """
    Plot simulated vs experimental signal for every diagnostic channel,
    grouped by diagnostic type (flux loops, tangential probes, normal
    probes). Ip is excluded from the plots.

    Flux-loop simulated values are multiplied by -1 before plotting.

    :param time_series: numpy array of time steps in seconds
    :param sim: (len(time_series), num_diagnostics) simulated signal array
    :param exp_data: (len(time_series), num_diagnostics) measured signal array
    :param save_dir: if given, each group's figure is saved to
        os.path.join(save_dir, f'sim_vs_exp_{group}.png'); otherwise the
        figures are shown interactively via plt.show()
    :return: dict of {group_name: Figure}
    """
    flux_label = [f'flux_loop{i}' for i in range(5)]
    tangent_label = [f'GBP{i+1}T' for i in range(12)]
    normal_label = [f'GBP{i+1}N' for i in range(12)]

    # (group name, channel labels, column slice, subplot grid shape)
    groups = [
        ('flux', flux_label, slice(0, 5), (1, 5)),
        ('tangent', tangent_label, slice(5, 17), (3, 4)),
        ('normal', normal_label, slice(17, 29), (3, 4)),
    ]

    figs = {}

    for name, labels, col_slice, (nrows, ncols) in groups:
        sim_group = sim[:, col_slice].copy()
        exp_group = exp_data[:, col_slice]

        fig, axs = plt.subplots(
            nrows, ncols,
            figsize=(4 * ncols, 3 * nrows),
            squeeze=False
        )
        axs_flat = axs.flatten()

        y_min = min(sim_group.min(), exp_group.min())
        y_max = max(sim_group.max(), exp_group.max())
        y_pad = 0.05 * (y_max - y_min) if y_max > y_min else 1.0

        for j, label in enumerate(labels):
            ax = axs_flat[j]

            ax.plot(
                time_series,
                sim_group[:, j],
                label='sim',
                color='tab:blue'
            )
            ax.plot(
                time_series,
                exp_group[:, j],
                label='exp',
                color='tab:red',
                linestyle='--'
            )

            ax.set_title(label, fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)

        # Hide unused axes
        for k in range(len(labels), len(axs_flat)):
            axs_flat[k].axis('off')

        axs_flat[0].legend(fontsize=8)
        fig.supxlabel('time [s]')
        fig.suptitle(f'Sim vs Exp -- {name}')
        fig.tight_layout()

        if save_dir is not None:
            fig.savefig(
                os.path.join(save_dir, f'sim_vs_exp_{name}.png')
            )
        else:
            plt.show()

        figs[name] = fig

    return figs
 
def calc_sigma(time_series: np.ndarray, solver, save_dir=None):
    residual, sim, exp_data = _calc_residual(time_series, solver)
 
    sigma = np.empty(num_diagnostics)

    for j in range(num_diagnostics):
        s = np.abs(sim[:, j])         # magnitude only
        active = s > 0.10 * s.max()
        r = residual[:, j]

        if active.any():
            offset = r[~active].mean()    # needs some silent points
            sigma[j] = np.sqrt(np.mean((r[active] - offset)**2))
        else:
            sigma[j] = np.std(r)

    # for group in (slice(0, 5), slice(5, 17), slice(17, 29)):
    # # #     # sigma[group] = np.maximum(sigma[group], np.mean(sigma[group]))
    #     sigma[group] = np.maximum(sigma[group], hmean(sigma[group]))
 
    if save_dir != None:
        _plot_sim_vs_exp(time_series, sim, exp_data, save_dir=save_dir)
 
    # TODO: prevent hard-coding
    sigma_flux = sigma[:5]        # indices 0–4      → 5
    sigma_tangent = sigma[5:17]   # indices 5–16     → 12
    sigma_normal = sigma[17:29]   # indices 17–28    → 12
    sigma_Ip = sigma[29]          # index 29         → 1
    return (sigma_flux, sigma_tangent, sigma_normal, sigma_Ip), sim, exp_data
 
def calc_sigma_preshot(solver, save_dir=None):
    pre_time = np.linspace(
        0, solver.tt1.get_discharge_time()[0], 20
        )
    return calc_sigma(pre_time, solver, save_dir)


# if __name__ == "__main__":
#     shot_number, run_number = 1641, 1003
#     tt1 = TT1Machine(shot=shot_number,run=run_number)
#     solver = EFIT(tt1)

#     with open("core/computed_green/G_coils_matrix/1641_64x64.pkl", "rb") as f:
#         solver.G_coils_matrix = pickle.load(f)

#     discharge_time = solver.tt1.get_discharge_time()

#     time_series = np.linspace(0,discharge_time[0],20)
#     sigma, sim, exp_data = calc_sigma(time_series, solver)

#     fig, axs = plt.subplots(nrows=3,ncols=1)

#     flux_label = [f'flux_loop{i+1}' for i in range(5)]
#     tangent_label = [f'GBP{i+1}T' for i in range(12)]
#     normal_label = [f'GBP{i+1}N' for i in range(12)]
#     axs[0].bar(flux_label, height=sigma[0])
#     axs[1].bar(tangent_label, height=sigma[1])
#     axs[2].bar(normal_label, height=sigma[2])

#     for ax in axs:
#         ax.set_yscale('log')
#         ax.tick_params(axis='x', labelrotation=45)

#     axs[0].set_ylabel("Mean squared residual of \n flux loops")
#     axs[1].set_ylabel("Mean squared residual of \n GBPT")
#     axs[2].set_ylabel("Mean squared residual of \n GBPN")

#     fig.suptitle(f"Residual comparing simulation and experimental measurement \n {shot_number=}, {run_number=}")
#     plt.show()
