"""
unit test file to the the classes
"""
import numpy as np
import os
from matplotlib import pyplot as plt
import pickle

from core.EFIT import EFIT, plot_crossection
from data_io.tt1_data_handling import TT1Machine
from reconstruction.plasma_model import PlasmaModel
from core.equilibrium_grid import EquilibriumGrid
from core.green_matrix import GreenMatrixGenerator

shot_number, run_number = 1641, 1003

flux_loop_slice_control = slice(None, 5)
probe_indices_control = [0,3,6,9]
time_control = 340

def update_params_tester(
    new_time=time_control,
    flux_loop_indices=flux_loop_slice_control,
    new_probe_indices=probe_indices_control,
    show_plot=False
    ) -> np.ndarray:
    # TODO: add case of new current density if needed

    # --- Control calculation ---

    tt1_control = TT1Machine(shot=shot_number, run=run_number)

    solver_control = EFIT(tt1_control, flux_loop_indices=flux_loop_slice_control, probe_indices=probe_indices_control)
    snapshot_control = solver_control.load_snapshot(time = time_control / 1000)

    # compute green matrix for vacuum flux
    # if this method is not manually called it will be called in EFIT.picard_optimization
    solver_control._cal_G_coils_matrix()

    # solutions to be compared
    history_control = solver_control.picard_optimization(prev_R=solver_control.R_center_vessel, prev_Z=solver_control.Z_center_vessel, verbose=False)
    psi_control = solver_control.psi_i_plasma

    # --- Experimental calculation ---
    # flux_loop_indices = slice(None, 5) #same parameter
    # probe_indices = [1,4,7,10]

    tt1_exp = TT1Machine(shot=shot_number,run=run_number)

    solver_exp = EFIT(tt1_exp, flux_loop_indices=flux_loop_indices, probe_indices=new_probe_indices)
    snapshot_exp = solver_exp.load_snapshot(time = new_time/1000)

    # compute green matrix for vacuum flux
    # if this method is not manually called it will be called in EFIT.picard_optimization
    solver_exp._cal_G_coils_matrix()

    # calculate once ignoring solutions
    solver_exp.picard_optimization(prev_R=solver_exp.R_center_vessel, prev_Z=solver_exp.Z_center_vessel, verbose=False)
    solver_exp.psi_i_plasma

    # update the diagnostic parameter
    solver_exp.update_params(
        new_time=time_control/1000, 
        new_flux_loop_indices=flux_loop_slice_control, 
        new_probe_indices=probe_indices_control
        )

    # store result
    history_exp = solver_exp.picard_optimization(prev_R=solver_exp.R_center_vessel, prev_Z=solver_exp.Z_center_vessel, verbose=False)
    psi_exp = solver_exp.psi_i_plasma

    diff = psi_exp - psi_control
    if show_plot:
        plot_crossection(tt1=tt1_control, grid=solver_control.grid, contour_value=diff)

    assert np.max(diff) < 1e-10, "Error occured in update_params(new_probe_indices)"

    return

if __name__ == "__main__":
    # # region --- test update params of EFIT class ---

    # # Magnetic probes
    # # Compare results from two EFIT obejcts. The first one (control) computes directly with magnetic probes
    # # [0,3,6,9]. The second one (exp) is switced from [1,4,7,10] to [0,3,6,9]

    # print("\033[92mTesting update_params in EFIT class (update probe_indices)\033[0m")  
    # update_params_tester(new_probe_indices=[1,4,7,10],show_plot=False)

    # # Flux loops
    # # Compare results from two EFIT obejcts. The first one (control) computes directly with flux_loop_indices
    # # slice(None,5). The second one (exp) is switced from slice(2,7) to slice(None,5)

    # print("\033[92mTesting update_params in EFIT class (update flux_loop_indices)\033[0m") 
    # update_params_tester(flux_loop_indices=slice(2,7),show_plot=False)

    # # Time change
    # # Compare results from two EFIT obejcts. The first one (control) computes directly with time
    # # 340 ms. The second one (exp) is switced from 380 ms to 340 ms.
    # print("\033[92mTesting update_params in EFIT class (update new_time)\033[0m")
    # update_params_tester(new_time=380/1000,show_plot=False)

    
    # # combine all previous tests
    # print("\033[92mTesting update_params in EFIT class (update all params)\033[0m")
    # update_params_tester(new_time=380/1000,new_probe_indices=[1,4,7,10], flux_loop_indices=slice(2,7), show_plot=False)
    # # endregion

    # # region --- test calculation of flux loops and tangential magnetic probe signals---
    # print("\033[92mTesting _calc_vacuum_flux_at_loop and _cal_bprobe in EFIT class (update new_time)\033[0m")

    # # Set up parameters and classes
    # tt1 = TT1Machine(shot=3543, run=1003) # use show without plasma
    # flux_loop_indices = slice(0,5)
    # probe_indices = list(range(0,12))

    # solver = EFIT(tt1, flux_loop_indices=flux_loop_indices, probe_indices=probe_indices)
    # snapshot = solver.load_snapshot(time = 0)

    # # calculate signals
    # flux_loop_signal = np.asarray(solver._cal_vacuum_flux_at_loop())
    # bprobe_signal = np.asarray(solver._cal_bprboe())

    # tol = 1e-4
    # errors = ["At start signal must be zero!"]

    # # check flux loops
    # bad_flux = np.abs(flux_loop_signal) >= tol
    # if np.any(bad_flux):
    #     errors.append(
    #         f"Flux loop signals too high at indices {np.where(bad_flux)[0].tolist()}: "
    #         f"{flux_loop_signal[bad_flux]}"
    #     )

    # # check magnetic probes
    # bad_probe = np.abs(bprobe_signal) >= tol
    # if np.any(bad_probe):
    #     errors.append(
    #         f"Magnetic probe signals too high at indices {np.where(bad_probe)[0].tolist()}: "
    #         f"{bprobe_signal[bad_probe]}"
    #     )

    # # raise all errors together
    # assert len(errors) == 1, "\n".join(errors)

    # # endregion

    # # region --- test 2nd order J_phi calculation ---

    # --- initialize solver class ---
    shot_num, run_num = 1, 1003

    tt1 = TT1Machine(shot=shot_num, run=run_num)

    solver = EFIT(tt1)
    solver.max_iterations = 100

    snapshot = solver.load_snapshot(time = 350 / 1000)

    with open("G_coils_matrix/1641.pkl", "rb") as f:
        solver.G_coils_matrix = pickle.load(f)

    # setup noise

    solver.noise_flux = lambda exp_flux: (
        10**round(np.log10(np.max(np.abs(exp_flux)))) *
        np.array([np.inf, np.inf, np.inf, np.inf, np.inf])
    )

    solver.noise_bprobe = lambda exp_bprobe: (
        10**round(np.log10(np.max(np.abs(exp_bprobe)))) * 
        np.array([1,1,1,1,1,1,1,1,1,1,1,1])
    )

    solver.noise_Ip = lambda exp_Ip: (
        10**round(np.log10(np.max(np.abs(exp_Ip))))
    )


    solver.tolerance = 1e-3
    # --- setup basis and equilibrium reconstruction ---
    n_pressure = 4
    n_toroidal = 2
    solver.plasma.set_basis(
        pressure_basis=[
            lambda R_in, psi_in, i=i: R_in * (psi_in**(i-1) - psi_in**i) 
            for i in range(1, n_pressure+1)
        ],
        
        toroidal_basis=[
            lambda R_in, psi_in, i=i: 1/(solver.plasma.mu0*R_in) * (psi_in**(i-1) - psi_in**i)
            for i in range(1,n_toroidal+1)
            ]
    )

    optimization_history:dict = solver.picard_optimization(
        prev_R=solver.R_center_vessel,
        prev_Z=solver.Z_center_vessel-0.1,
        verbose=True,
        # save_path = os.path.join('psi_iteration','0')
    )

    fig, ax = plt.subplots(1,1,figsize=(8,6))

    pcm = ax.pcolormesh(solver.grid.R, solver.grid.Z, solver.J_phi_scaled)
    cbar = fig.colorbar(pcm, ax = ax)

    cbar.set_label(r"$J_\phi$")

    ax.set_xlabel("R")
    ax.set_ylabel("Z")

    ax.axvline(0.65, ls = '--', color = 'gray')
    ax.axhline(0, ls = '--', color = 'gray')

    plt.show()
    # endregion