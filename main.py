import os
import pickle
import warnings

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt

from core.EFIT import EFIT
from core.weight import calc_sigma
from data_io.tt1_data_handling import TT1Machine
from reconstruction.extremum_solver import NewtonExtremum

warnings.filterwarnings('ignore')

def print_sigma_weight(diagnostic, sigma):
    weight = 1.0 / sigma
    print(f"{diagnostic}: sigma = {sigma:.6e}, weight = {weight:.6e}")
    return weight

def save_shot_to_hdf5(filename, shot_num, macro_quant):

    with h5py.File(filename, "a") as f:

        shot = f.require_group(f"shots/{shot_num}")

        data = {
            "time": macro_quant["time"],
            "R_shift": macro_quant["R_center"],
            "R_err": macro_quant["R_err"],
            "Z_shift": macro_quant["Z_center"],
            "Z_err": macro_quant["Z_err"],
            "a_minor": macro_quant["a_minor"],
        }

        for name, values in data.items():

            # Replace existing dataset
            if name in shot:
                del shot[name]

            shot.create_dataset(
                name,
                data=np.asarray(values)
            )
            
# shot_lst = (list(range(4380,4385+1)) + list(range(4389,4394+1)))
shot_lst = [4398]
run_num = 1003
for shot_num in shot_lst:
    save_path = os.path.join('result', str(shot_num))
    os.makedirs(save_path, exist_ok=True)

    # region --- instantiate EFIT class ---
    solver = EFIT(shot_num, run_num)
    
    # setup optimization parameters
    solver.max_iterations = 50
    solver.tolerance = 1e-3
    solver.mixing_fraction = 0.55

    # calculate sigma from pre-shot window
    discharge_begin, discharge_end = solver.tt1.get_discharge_time()
    time = np.linspace(0, discharge_begin, 20)

    (sigma_flux, sigma_tangent, sigma_normal, sigma_Ip), *_ = calc_sigma(time, solver, save_dir=save_path)
    solver.tt1.plot_active_coils().savefig(os.path.join(save_path, 'active_coils'))

    # region print weights
    # Flux loops: flux_loops[0] ... flux_loops[4]
    for i, sigma in enumerate(sigma_flux):
        print_sigma_weight(f"flux_loops{i}", sigma)


    # Magnetic probes: GBP1T ... GBP12T
    for i, sigma in enumerate(sigma_tangent, start=1):
        print_sigma_weight(f"GBP{i}T", sigma)

    for i, sigma in enumerate(sigma_normal, start=1):
            print_sigma_weight(f"GBP{i}N", sigma)


    # Rogowski coil
    print_sigma_weight("Rogowski", sigma_Ip)

    # create bar plot
    labels = (
        [f"flux_loops{i}" for i in range(len(sigma_flux))]
        + [f"GBP{i}T" for i in range(1, len(sigma_tangent) + 1)]
        + [f"GBP{i}N" for i in range(1, len(sigma_tangent) + 1)]
        + ['Ip']
    )

    values = np.concatenate([
        np.asarray(1/sigma_flux),
        np.asarray(1/sigma_tangent),
        np.asarray(1/sigma_normal),
        np.asarray([1/sigma_Ip])
    ])

    # Bar plot
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(labels, values)

    # Logarithmic y-axis
    ax.set_yscale("log")

    ax.set_ylabel(r"$1/\sigma$")
    ax.set_xlabel("Diagnostic")
    ax.set_title(f"Diagnostics Weights {shot_num=}")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'weights'))
    plt.close()
    # endregion

    solver.noise_flux = lambda exp_flux: sigma_flux
    solver.noise_tangent = lambda exp_bprobe: sigma_tangent
    solver.noise_normal = lambda exp_bprobe: np.ones(12) * np.inf

    # TODO: include Ip to optimization
    solver.noise_Ip = lambda exp_Ip: sigma_Ip * np.inf

    # endregion

    # region --- instantiate NewtonExtremum class ---
    # TODO: simplify initialization
    newton_solver = NewtonExtremum(
            np.zeros((solver.grid.nr, solver.grid.nz)),
            solver.grid
    )
    # endregion

    # region --- set time grid ---
    t_min, t_max = solver.tt1.get_discharge_time()
    time_arr = np.arange(t_min, t_max, 2e-3)
    # endregion

    # region --- set parameters to record ---
    record_opt_signal = True
    record_beta = True

    record_pressure = False
    record_psi = False
    record_J = False

    if record_pressure: os.makedirs(os.path.join(save_path, 'pressure'), exist_ok=True)
    if record_psi: os.makedirs(os.path.join(save_path, 'psi'), exist_ok=True)
    if record_J: os.makedirs(os.path.join(save_path, 'J'), exist_ok=True)
    # endregion

    # region --- helper functions ---
    def magnetic_axis_in_vessel(R, Z):
        displacement = np.sqrt(
            (R - solver.R_center_vessel) ** 2 +
            (Z - solver.Z_center_vessel) ** 2
        )
        in_vessel = displacement < 0.20
        return in_vessel

    def set_basis_and_regularization(solver, n_pressure, n_toroidal, L, lambda_reg):
        """Configure pressure/toroidal basis and regularization for a given order."""
        solver.plasma.L = L
        solver.plasma.lambda_reg = lambda_reg

        solver.plasma.set_basis(
            pressure_basis=[
                lambda R_in, psi_in, i=i: R_in * psi_in **i
                for i in range(1, n_pressure + 1)
            ],
            toroidal_basis=[
                lambda R_in, psi_in, i=i: 1 / (solver.plasma.mu0 * R_in) * psi_in ** i
                for i in range(1, n_toroidal + 1)
            ],
        )

    def run_two_stage_reconstruction(solver, prev_R, prev_Z):
        """
        Run a two-stage equilibrium reconstruction:
        1) 4th-order pressure, 1st-order toroidal (regularized)
        2) 1st-order pressure, 1st-order toroidal (unregularized), using stage 1 as init
        Returns the optimization history from the second stage.
        """
        # Stage 1: higher-order
        L = np.diag([1.0,1.0,1.0])
        set_basis_and_regularization(solver, n_pressure=2, n_toroidal=1, L=L, lambda_reg=1e-11)
        history = solver.picard_optimization(prev_R=prev_R, prev_Z=prev_Z, verbose=False)

        # Use stage 1 result as initial guess for stage 2
        solver.J_phi_scaled_init = solver.J_phi_scaled

        # # Stage 2: first-order
        L = np.diag([1.0,1.0])
        set_basis_and_regularization(solver, n_pressure=1, n_toroidal=1, L=L, lambda_reg=0)
        history = solver.picard_optimization(prev_R=prev_R, prev_Z=prev_Z, verbose=False)
        return history

    def extract_macroscopic_quantities(solver, newton_solver, history, get_error = True):
        """
        Compute magnetic axis location, error estimates, and minor radius.
        Returns: R_opt, Z_opt, R_err, Z_err, a_minor
        """
        newton_solver.update_psi(solver.psi_i_plasma)
        R_opt, Z_opt = newton_solver.find_extremum(
            X0=(history["R_center"][-1], history["Z_center"][-1])
        )
        a_minor = history["a_minor"][-1]

        if not get_error:
            return R_opt, Z_opt, 0, 0, a_minor

        # Uncertainty propagation for magnetic axis
        try:
            cov_u = solver.plasma.calc_coeff_cov(solver.plasma.U)
        
            H_u = solver.plasma.calc_coeff_jacobian(solver.grid)
            cov_psi = solver.plasma.calc_psi_cov(
                solver.G_plasma_matrix, solver.grid, H_u, cov_u
            )
            sigma_psi = np.sqrt(np.diag(cov_psi)).reshape(solver.grid.nr, solver.grid.nz)
            R_err, Z_err = newton_solver.location_error(sigma_psi)
            
        except np.linalg.LinAlgError:
            print(f"Unable to calculate error at {solver._current_time} s")
            return R_opt, Z_opt, 0, 0, a_minor

        return R_opt, Z_opt, R_err, Z_err, a_minor

    def save_macro(macro_quant: dict, time, R_opt, Z_opt, a_minor, R_err, Z_err):
        macro_quant["time"].append(time)
        macro_quant["R_center"].append(R_opt)
        macro_quant["Z_center"].append(Z_opt)
        macro_quant["a_minor"].append(a_minor)
        macro_quant["R_err"].append(R_err)
        macro_quant["Z_err"].append(Z_err)

    def countourf_helper(solver, value, save_path, contour_label):
        fig, ax = plt.subplots(1,1,figsize=(8,6))

        pcolor = ax.contourf(
            solver.grid.R,
            solver.grid.Z,
            value,
            cmap='plasma'
        )

        fig.colorbar(pcolor, ax=ax, label=contour_label)
        fig.suptitle(f'shot number: {solver.tt1.shot}, time: {solver._current_time:.4f} s')
        plt.tight_layout()

        fig.savefig(save_path)
        fig.clf()

    def record_opt_helper(solver, opt_signal, meas_signal):
        """
        Append optimized model signal and diagnostic signal rows.
        """
        # Optimized signal
        new_row = np.concatenate([
            [solver._current_time], (solver.plasma.A @ solver.plasma.U)
        ])
        opt_signal.append(new_row)

        # Diagnostic signal
        new_row = np.concatenate([
            [solver._current_time], 
            solver.plasma.b_vector
        ])
        meas_signal.append(new_row)
    # endregion

    # region --- reconstruction time loop ---

    # prepare storage for results
    macro_quant = {
        "time": [],
        "R_center": [],
        "R_err": [],
        "Z_center": [],
        "Z_err": [], 
        "a_minor": [],
        }

    opt_signal = []
    meas_signal = []
    beta = []

    # TODO: remove manual initialization in future
    # region initialize guess
    prev_R, prev_Z = 0.65, 0.00
    solver.J_phi_scaled_init = None
    # endregion

    # Main time loop

    for i in tqdm(
            range(len(time_arr)), desc=f"analyzing {shot_num=}"
    ):
        # update data to new time step
        curr_time = time_arr[i]
        solver.update_params(new_time = curr_time)

        # check displacement condition
        if not magnetic_axis_in_vessel(prev_R, prev_Z):
            print(f"Displacement at {curr_time:.4f} s is outside of vacuum vessel")
            print("Reinitializing guess to center!")
            solver.J_phi_scaled_init = solver.initialize_scaled_J(prev_R, prev_Z)

        # perform equilibrium reconstruction
        optimization_history = run_two_stage_reconstruction(solver, prev_R, prev_Z)

        # Check convergence (reinitialize guess if not converge and skip)
        if optimization_history['delta_psi'][-1] > solver.tolerance:
            print(f"Unconverged solution {curr_time=} s")
            solver.J_phi_scaled_init = solver.initialize_scaled_J(prev_R, prev_Z)
            # continue

        # Extract macroscopic quantities
        R_opt, Z_opt, R_err, Z_err, a_minor = extract_macroscopic_quantities(
            solver, newton_solver, optimization_history
        )
        a_minor = optimization_history['a_minor'][-1]
        save_macro(macro_quant, solver._current_time, R_opt, Z_opt, a_minor, R_err, Z_err)

        # update displacement
        prev_R, prev_Z = R_opt, Z_opt

        # save pressure and / or beta_poloidal
        if record_pressure or record_beta:
            pressure = np.abs(solver.plasma.calc_plasma_pressure(solver.grid))
            if record_pressure:
                dir_path = os.path.join(save_path, 'pressure')

                countourf_helper(
                    solver,
                    pressure,
                    save_path = os.path.join(dir_path, f'{curr_time:.4f}.png'),
                    contour_label='Pressure [Pa]',
                )

            if record_beta:
                beta.append(solver.plasma.calc_beta_poloidal(
                    pressure, solver.grid, solver.snapshot["Ip"][0], optimization_history['a_minor'][-1] + 1e-10
                ))

        # record optimized diagnostic signal
        if record_opt_signal:
            record_opt_helper(solver, opt_signal, meas_signal)

        if record_psi:
            dir_path = os.path.join(save_path, 'psi')

            countourf_helper(
                solver,
                solver.psi_i_plasma,
                save_path = os.path.join(dir_path, f'{curr_time:.4f}.png'),
                contour_label=r'$\psi$ [Wb/2$\pi$]',
            )

        if record_J:
            dir_path = os.path.join(save_path, 'J')

            countourf_helper(
                solver,
                solver.J_phi_scaled,
                save_path = os.path.join(dir_path, f'{curr_time:.4f}.png'),
                contour_label='Toroidal Current Density [A/m^2]',
            )

        solver.J_phi_scaled_init = solver.J_phi_scaled
    # endregion

    # region --- save as h5py ---
    save_shot_to_hdf5(
        "result/experiment.h5",
        shot_num,
        macro_quant
    )

    # record beta of multiple shots
    try:
        with open('beta_boronization.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        data = {}

    data[shot_num] = beta

    with open('beta_boronization.pkl', 'wb') as f:
        pickle.dump(data, f)

    # region --- plots post processed quantities ---
    # region displacement
    fig, (ax_r, ax_z, ax_a) = plt.subplots(
        nrows=3, ncols=1, figsize=(8, 7), sharex=True
    )

    t_min_ms, t_max_ms = macro_quant['time'][0], macro_quant['time'][-1]

    # --- R axis ---
    ax_r.errorbar(
        macro_quant['time'], macro_quant["R_center"], yerr=macro_quant["R_err"],
        color="blue", label="EFIT", marker="."
    )
    ax_r.hlines(
        solver.R_center_vessel, t_min_ms, t_max_ms,
        colors="k", linestyles="dashed", label="R_center_vessel"
    )
    ax_r.set_ylabel("R_axis (m)")
    ax_r.set_ylim(0.45, 0.85)
    ax_r.grid(True)
    ax_r.legend(frameon=False)

    # --- Z axis ---
    ax_z.errorbar(
        macro_quant['time'], macro_quant["Z_center"], yerr=macro_quant["Z_err"],
        color="red", label="EFIT", marker="."
    )
    ax_z.set_ylabel("Z_axis (m)")
    ax_z.set_ylim(-0.2, 0.2)
    ax_z.grid(True)
    ax_z.legend(frameon=False)

    # --- a_minor ---
    ax_a.plot(
        macro_quant['time'], macro_quant["a_minor"],
        color="green", label="EFIT", marker="."
    )
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("a_minor (m)")
    ax_a.set_ylim(0.0, 0.25)
    ax_a.grid(True)
    ax_a.legend(frameon=False)

    # X-axis limits
    ax_a.set_xlim(time_arr[0], time_arr[-1])

    # Layout and title
    ax_r.set_title(
        f"Evolution of Plasma Axis Position (R_axis and Z_axis) Over Time\nShot {shot_num}/{run_num}",
        y=1.05,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'Displacement.png'))
    # endregion

    # region opt_signal
    if record_opt_signal:
        from sim_data import plot_flux, plot_bprobe

        # Build DataFrame for optimized signals
        columns = (
            ['time']
            + [f"flux_loops{i}" for i in range(5)]
            + [f"GBP{i + 1}T" for i in range(12)]
            + [f"GBP{i + 1}N" for i in range(12)]
            + ["Ip"]
        )
        opt_signal_df = pd.DataFrame(data=opt_signal, columns=columns)
        meas_signal_df = pd.DataFrame(data=meas_signal, columns=columns)

        # --- Flux signal plot ---
        fig_flux, ax_flux = plot_flux(df_sim=opt_signal_df, label="optimized signal")

        for i, ax in enumerate(ax_flux):
            ax.plot(meas_signal_df['time'], meas_signal_df[f'flux_loops{i}'],label="measured", color="red", linestyle="--")
            ax.set_ylim(-0.1,0)
            ax.legend()

        fig_flux.suptitle(f"Comparison of optimized poloidal flux and measured (shot {shot_num})")
        fig_flux.savefig(os.path.join(save_path, 'opt_flux.png'))

        # --- GBPT signal plot ---
        fig_bprobe, ax_bprobe = plot_bprobe(df_sim=opt_signal_df, label="optimized signal", projection='GBPT')

        for i, ax in enumerate(ax_bprobe.flatten()):
            ax.plot(meas_signal_df['time'], meas_signal_df[f'GBP{i+1}T'], label="measured", color="red", linestyle="--")
            ax.set_ylim(-0.1,0.1)
            ax.legend(loc="lower right")

        fig_bprobe.suptitle(
            f"Comparison of optimized B-probe and measured signals\n(shot {shot_num})"
        )

        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'gbpt.png'))

        # --- GBPN signal plot ---
        fig_bprobe, ax_bprobe = plot_bprobe(df_sim=opt_signal_df, label="optimized signal", projection='GBPN')

        for i, ax in enumerate(ax_bprobe.flatten()):
            ax.plot(meas_signal_df['time'], meas_signal_df[f'GBP{i+1}N'], label="measured", color="red", linestyle="--")
            ax.set_ylim(-0.1,0.1)
            ax.legend(loc="lower right")

        fig_bprobe.suptitle(
            f"Comparison of optimized B-probe and measured signals\n(shot {shot_num})"
        )

        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'gbpn.png'))
        
        # --- Ip signal plot ---
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        # Extract signals
        opt_ip = np.asarray(opt_signal_df['Ip'])
        meas_ip = np.asarray(meas_signal_df['Ip'])

        # RMSE
        rmse = np.sqrt(np.mean((opt_ip - meas_ip) ** 2))

        # RMSE as percentage of measured signal RMS
        rmse_percent = (
            rmse / np.sqrt(np.mean(meas_ip ** 2))
        ) * 100

        ax.plot(
            opt_signal_df['time'],
            opt_ip,
            label='optimized',
            color='blue'
        )

        ax.plot(
            meas_signal_df['time'],
            meas_ip,
            label='raw',
            color='red',
            ls='--'
        )

        ax.set_xlabel('time [s]')
        ax.set_ylabel('Ip [A]')

        # Add RMSE % to legend
        ax.legend(
            title=f'RMSE = {rmse_percent:.2f}%'
        )

        fig.suptitle(
            f"Comparison of optimized Ip and measured Ip\n(shot {shot_num})"
        )

        plt.savefig(
            os.path.join(save_path, 'opt_ip.png')
        )
    # endregion

    # region record beta poloidal
    if record_beta:
        beta = np.asarray(beta)

        mask = np.isfinite(beta) & (0 < beta) & (np.abs(beta) < 5)
        beta_filtered = beta[mask]

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.hist(beta_filtered, bins=30)

        ax.set_xlabel(r'$\beta_p$')
        ax.set_ylabel('Count')
        ax.set_title(
            f'Distribution of confinement quality \n'
            f'{shot_num=}, {run_num=}'
        )

        ax.axvline(np.mean(beta[mask]), color = 'red', ls = '--')

        ax.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_path, 'beta.png'))
    # endregion

    # endregion
