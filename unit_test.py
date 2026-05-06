"""
unit test file to the the classes
"""
import numpy as np

from EFIT import EFIT, plot_crossection
from tt1_data_handling import TT1Machine

shot_number, run_number = 1641, 1003

flux_loop_slice_control = slice(None, 5)
probe_indices_control = [0,3,6,9]
time_control = 340

def update_params_tester(
    new_time=time_control,
    new_flux_loop_slice=flux_loop_slice_control,
    new_probe_indices=probe_indices_control,
    show_plot=False
    ) -> np.ndarray:
    # TODO: add case of new current density if needed

    # --- Control calculation ---

    tt1_control = TT1Machine(shot=shot_number, run=run_number)

    solver_control = EFIT(tt1_control, flux_loop_slice=flux_loop_slice_control, probe_indices=probe_indices_control)
    snapshot_control = solver_control.load_snapshot(time = time_control / 1000)

    # compute green matrix for vacuum flux
    # if this method is not manually called it will be called in EFIT.picard_optimization
    solver_control._cal_G_coils_matrix()

    # solutions to be compared
    history_control = solver_control.picard_optimization(prev_R=solver_control.R_center_vessel, prev_Z=solver_control.Z_center_vessel, verbose=False)
    psi_control = solver_control.psi_i_total

    # --- Experimental calculation ---
    # flux_loop_slice = slice(None, 5) #same parameter
    # probe_indices = [1,4,7,10]

    tt1_exp = TT1Machine(shot=shot_number,run=run_number)

    solver_exp = EFIT(tt1_exp, flux_loop_slice=new_flux_loop_slice, probe_indices=new_probe_indices)
    snapshot_exp = solver_exp.load_snapshot(time = new_time/1000)

    # compute green matrix for vacuum flux
    # if this method is not manually called it will be called in EFIT.picard_optimization
    solver_exp._cal_G_coils_matrix()

    # calculate once ignoring solutions
    solver_exp.picard_optimization(prev_R=solver_exp.R_center_vessel, prev_Z=solver_exp.Z_center_vessel, verbose=False)
    solver_exp.psi_i_total

    # update the diagnostic parameter
    solver_exp.update_params(
        new_time=time_control/1000, 
        new_flux_loop_slice=flux_loop_slice_control, 
        new_probe_indices=probe_indices_control
        )

    # store result
    history_exp = solver_exp.picard_optimization(prev_R=solver_exp.R_center_vessel, prev_Z=solver_exp.Z_center_vessel, verbose=False)
    psi_exp = solver_exp.psi_i_total

    diff = psi_exp - psi_control
    if show_plot:
        plot_crossection(tt1=tt1_control, grid=solver_control.grid, contour_value=diff)

    assert np.max(diff) < 1e-10, "Error occured in update_params(new_probe_indices)"

    return

if __name__ == "__main__":
    # --- test update params of EFIT class ---

    # Magnetic probes
    # Compare results from two EFIT obejcts. The first one (control) computes directly with magnetic probes
    # [0,3,6,9]. The second one (exp) is switced from [1,4,7,10] to [0,3,6,9]

    print("\033[92mTesting update_params in EFIT class (update probe_indices)\033[0m")  
    update_params_tester(new_probe_indices=[1,4,7,10],show_plot=False)

    # Flux loops
    # Compare results from two EFIT obejcts. The first one (control) computes directly with flux_loop_slice
    # slice(None,5). The second one (exp) is switced from slice(2,7) to slice(None,5)

    print("\033[92mTesting update_params in EFIT class (update flux_loop_slice)\033[0m") 
    update_params_tester(new_flux_loop_slice=slice(2,7),show_plot=False)

    # Time change
    # Compare results from two EFIT obejcts. The first one (control) computes directly with time
    # 340 ms. The second one (exp) is switced from 380 ms to 340 ms.
    print("\033[92mTesting update_params in EFIT class (update flux_loop_slice)\033[0m")
    update_params_tester(new_time=380/1000,show_plot=False)

    
    # combine all previous tests
    print("\033[92mTesting update_params in EFIT class (update all params)\033[0m")
    update_params_tester(new_time=380/1000,new_probe_indices=[1,4,7,10], new_flux_loop_slice=slice(2,7), show_plot=False)