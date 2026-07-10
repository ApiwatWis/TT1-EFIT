import numpy as np
from matplotlib import pyplot as plt
import pickle
from tqdm import tqdm
import os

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
        solver.update_params(new_time = curr_time)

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
        [lambda_reg], L.flatten()
    ])

    # random index variable to perturb

    # if all of L are zero don't perturb lambda_reg
    if np.all(L == 0):
        idx = np.random.randint(low=1, high=len(params))
    else:
        idx = np.random.randint(low=0, high=len(params))

    # perturb by random fraction to params[idx]
    if params[idx] == 0.0 and idx >= 1:
        params[idx] += np.random.uniform(-10, 10)
    else:
        params[idx] += params[idx] * np.random.uniform(-100, 100)

    pert_lambda_reg = params[0]
    pert_L = params[1:].reshape(L.shape)

    return pert_lambda_reg, pert_L

if __name__ == "__main__":
    # region --- Setup EFIT solver class ---
    shot_number = 1641
    tt1 = TT1Machine(shot=shot_number, run=1003)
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
    t_min, t_max = 340e-3, 420e-3  # minimum and maximum time flag to consider
    n_rows = 20     # number of rows in X_tfm to keep

    TFM_data = np.loadtxt(fname="TFM.csv", skiprows=1, delimiter=",")
    X_tfm = np.column_stack([TFM_data[:,0] * 1e-3, TFM_data[:,2] + 0.65, TFM_data[:,3]])

    # keep only specific times
    X_tfm = X_tfm[(t_min<X_tfm[:,0]) & (X_tfm[:,0] < t_max)]

    # select n equally spaced rows
    indices = np.linspace(0, len(X_tfm)-1, n_rows, dtype=int)
    X_tfm = X_tfm[indices]
    # endregion

    # region --- Regularization parameters Hill climbing ---
    hill_iteration = 4000

    # initialize regularization parameters
    best_lambda = 2.0341e-9
    best_L = np.diag((0.275,-68.092,0.005))

    best_score = 4.1722e-4

    output_dir = f"hill_climb_plots/{shot_number}"
    os.makedirs(output_dir, exist_ok=True)
    for i in range(hill_iteration):
        try:
            trial_lambda, trial_L = perturb_reg(best_lambda, best_L)

            X_efit = calc_displacement_series(
                solver,
                time_arr=X_tfm[:, 0],
                lambda_reg=trial_lambda,
                L=trial_L,
            )

            score = MSE(X_efit[:, 1:], X_tfm[:, 1:])

                    # Clear terminal
            os.system("cls" if os.name == "nt" else "clear")

            print(f"\033[92miteration {i}/{hill_iteration}\033[0m")
            print(f"Current score : {score:.4e}")
            print(f"Best score    : {best_score:.4e}")
            print(f"trial_lambda  : {trial_lambda:.4e}")
            print("trial_L:")
            print(trial_L)
            print()

            if score < best_score:
                best_score = score
                best_lambda = trial_lambda
                best_L = trial_L

                # Convert L matrix to a nicely formatted string
                L_str = np.array2string(
                    trial_L,
                    precision=3,
                    suppress_small=True,
                    separator=", ",
                    max_line_width=50,
                )

                param_text = (
                    f"Iteration: {i}\n"
                    f"MSE: {score:.4e}\n"
                    f"lambda = {trial_lambda:.4e}\n\n"
                    f"L =\n{L_str}"
                )

                fig, ax = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

                # ΔR
                ax[0].plot(X_tfm[:, 0] * 1e3, X_tfm[:, 1], label="TFM")
                ax[0].plot(X_efit[:, 0] * 1e3, X_efit[:, 1], label="EFIT")
                ax[0].set_ylabel(r"$\Delta_R$")
                ax[0].legend()

                # ΔZ
                ax[1].plot(X_tfm[:, 0] * 1e3, X_tfm[:, 2], label="TFM")
                ax[1].plot(X_efit[:, 0] * 1e3, X_efit[:, 2], label="EFIT")
                ax[1].set_ylabel(r"$\Delta_Z$")
                ax[1].set_xlabel("Time (ms)")
                ax[1].legend()

                # Write parameters on the figure
                fig.text(
                    0.02,
                    0.98,
                    param_text,
                    ha="left",
                    va="top",
                    fontsize=8,
                    family="monospace",
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="gray"),
                )

                # Leave room at the top for the text box
                fig.tight_layout(rect=[0, 0, 1, 0.75])

                fig.savefig(
                    os.path.join(output_dir, f"iter_{i:04d}.png"),
                    dpi=150,
                    bbox_inches="tight",
                )

                plt.close(fig)

        except Exception as e:
            print(f"Iteration {i} failed: {e}")
            print(f"trial lambda_reg: {trial_lambda}")
            print(f"trial L: {trial_L}")

    print(f"Best MSE score: {best_score:.4e}")
    print(f"Best lambda: {best_lambda:.4e}")
    print("Best L:")
    print(best_L)
    # endregion
