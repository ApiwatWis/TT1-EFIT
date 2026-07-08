import numpy as np
from matplotlib import pyplot as plt
import pickle
from tqdm import tqdm

from EFIT import EFIT
from tt1_data_handling import TT1Machine
from extremum_solver import naive_peak

def MSE(X1: np.ndarray, X2: np.ndarray):
    """Root mean square of X1 and X2 array"""
    if X1.shape != X2.shape: raise ValueError(f"shape of X1:{X1.shape} does not match shape of X2:{X2.shape}")
    return np.mean((X1 - X2)**2)

def calc_displacement_series(solver: EFIT, time_arr: np.ndarray, lambda_reg: float, L: np.ndarray):
    """
    Calculate location of magnetic axis psi_0
    """

    # --- assign regularizaiton values ---
    solver.plasma.lambda_reg = lambda_reg
    solver.plasma.L = L

    # --- determine displacement of magnetic axis ---
    displacement_result = np.zeros((len(time_arr), 3)) # time, dR, dZ

    prev_R, prev_Z = solver.R_center_vessel, solver.Z_center_vessel
    for idx in range(len(time_arr)):
        curr_time = time_arr[idx]
        
        # update diagnostic signal to new time step
        solver.update_params(new_time = curr_time / 1000.0)

        # check displacement condition
        prev_displacement = np.sqrt((prev_R - solver.R_center_vessel)**2 + (prev_Z - solver.Z_center_vessel)**2)

        if prev_displacement > 0.20: 
            prev_R, prev_Z = solver.R_center_vessel, solver.Z_center_vessel

        # Equilibrium reconstruction
        solver.picard_optimization(prev_R=prev_R, prev_Z=prev_Z, verbose=False)

        # find location of magnetic axis and store result
        R_opt, Z_opt = naive_peak(solver.psi_i_plasma, solver.grid)

        displacement_result[idx] = [curr_time, R_opt, Z_opt]
    
    return displacement_result

def perturb_reg(lambda_reg: float, L: np.ndarray):
    params = np.concatenate([
        [lambda_reg], L.diagonal()
        ])

    # random index variable to perturb
    idx = np.random.randint(low=0, high=len(params))

    # perturb by random fraction to params[idx]
    params[idx] += params[idx] * np.random.uniform(-0.1,0.1)

    pert_lambda_reg = params[0]
    pert_L = np.diag(params[1:])

    return pert_lambda_reg, pert_L

if __name__ == "__main__":
    # region --- Setup EFIT solver class ---
    tt1 = TT1Machine(shot=1641, run=1003)
    solver = EFIT(tt1)

    # --- load green matrix ---
    with open("G_coils_matrix/1641.pkl", "rb") as f:
        solver.G_coils_matrix = pickle.load(f)

    # --- Setup weights parameters ---

    solver.noise_flux = lambda exp_flux: (
        10**np.round(np.log10(np.abs(exp_flux))) *
        np.array([np.inf, 1, 1, 1, 1])
    )

    solver.noise_bprobe = lambda exp_bprobe: (
        10**np.round(np.log10(np.abs(exp_bprobe)))* 
        np.array([1,1,1,1,1,np.inf,1,1,1,1,np.inf,np.inf])
    )

    solver.noise_Ip = lambda exp_Ip: (
        10**np.round(np.log10(np.abs(exp_Ip)))
    )

    # --- setup basis functions ---
    n_pressure = 2
    n_toroidal = 1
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

    # endregion

    # region --- Load result from Toroidal Filament Model ---

    X_tfm = np.column_stack((
        np.linspace(0, 10, 10),
        np.zeros((10, 2))
    ))    
    # endregion

    # region --- Regularization parameters Hill climbing ---
    hill_iteration = 5

    # initialize regularization parameters
    best_lambda = 1e-5
    best_L = np.diag(np.ones(solver.plasma.num_basis))

    best_score = np.inf
    for _ in tqdm(range(hill_iteration)):
        trial_lambda, trial_L = perturb_reg(best_lambda, best_L)

        X_efit = calc_displacement_series(
            solver,
            time_arr=X_tfm[:, 0],
            lambda_reg=trial_lambda,
            L=trial_L,
        )

        score = MSE(X_efit[:, 1:], X_tfm[:, 1:])

        if score < best_score:
            best_score = score
            best_lambda = trial_lambda
            best_L = trial_L

    print(f"Best MSE score: {best_score}")
    print(f"Best lambda: {best_lambda}")
    print("Best L:")
    print(best_L)
    # endregion