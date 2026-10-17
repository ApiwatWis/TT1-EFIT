"""
Attempt to optimize the values of EFIT.Te_T and EFIT.ne_n using Hill-climbing algorithm

Since the physical values of the conversion differ for all shots, hill-climbing is chosen
to optimize parameters for a specific shot instead of finding a generalized value for all shots.
"""

import numpy as np

from core.EFIT import EFIT
from core.weight import calc_sigma_preshot


output_path = 'hcnHillClimb.txt'
# --- Solver setup ---

shot_num, run_num = 4048, 1003
solver = EFIT(shot_num, run_num)

sigma = calc_sigma_preshot(solver)[0]
sigma = [i for i in sigma]
sigma[-2] *= 1000.0
sigma[-1] *= np.inf
solver.set_sigma(sigma, print_weights=True)

t1, t2, time_step = 0.340, 0.400, 8e-3
series_snapshot = solver.tt1.get_snapshot(np.arange(t1, t2, time_step))
raw_HCN3 = series_snapshot['HCN'][:, 2]

# --- Hill climb optimization ---

max_iteration = 1000


def MSE_score(raw, calc):
    assert len(raw) == len(calc)
    return np.sum((raw - calc) ** 2) / len(raw)


def perturb_param(solver, sigma=0.1):
    param = np.random.choice(['Te_T', 'ne_n'])
    factor = np.exp(np.random.normal(0, sigma))
    setattr(solver, param, getattr(solver, param) * factor)
    return param


best_score = 1.639e18 ** 2
best_param = (solver.Te_T, solver.ne_n)
score_history = []

for it in range(max_iteration):
    perturbed = perturb_param(solver)

    try:
        solver.series_reconstruction(
            t1=t1, t2=t2,
            time_step=time_step, save_GEQDSK=False, save_hdf5=False
        )
        n_line = solver.n_line_signal['n3_line'] / 5 + 0.25e19
        mse_score = MSE_score(raw_HCN3, n_line)
    except Exception as e:
        print(f"[iter {it}] reconstruction failed ({e}), reverting")
        solver.Te_T, solver.ne_n = best_param
        score_history.append((it, solver.Te_T, solver.ne_n, np.nan))
        continue

    # reset initial guess for next iteration
    solver.J_phi_scaled_init = solver.initialize_scaled_J(0.65, 0.00)

    if mse_score < best_score:
        best_score = mse_score
        best_param = (solver.Te_T, solver.ne_n)
    else:
        solver.Te_T, solver.ne_n = best_param

    score_history.append((it, solver.Te_T, solver.ne_n, mse_score))
    print(f"[iter {it}] perturbed={perturbed} Te_T={solver.Te_T:.4g} "
          f"ne_n={solver.ne_n:.4g} mse={mse_score:.4e} best={best_score:.4e}")

final_line = f"Best: Te_T={best_param[0]:.4g}, ne_n={best_param[1]:.4g}, score={best_score:.4e}"
print(final_line)

with open(output_path, "w") as f:
    f.write(final_line + "\n")
