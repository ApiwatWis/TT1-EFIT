import warnings

import numpy as np

from core.EFIT import EFIT
from core.weight import calc_sigma_preshot

import time

warnings.filterwarnings('ignore')

# shot_lst = [1641,2183,4048]
# run_lst = [1003] * len(shot_lst)

# for shot_num, run_num in zip(shot_lst, run_lst):

#     solver = EFIT(shot_num, run_num)

#     sigma = calc_sigma_preshot(solver)[0]
#     sigma = [i for i in sigma]
#     sigma[-2] *= 100.0 # scale weights of all GBPN
#     sigma[-1] *= np.inf # scale weight of Ip
#     solver.set_sigma(sigma, print_weights=True)

#     start = time.perf_counter()

#     solver.series_reconstruction(
#         # t1=0.340,t2=0.400,
#         time_step=2e-3, save_GEQDSK=False, save_hdf5=True
#     )

#     end = time.perf_counter()

#     elapsed = (end - start)
#     print(len(solver.plasma_disp['R_axis']))
#     mean = elapsed/len(solver.plasma_disp['R_axis'])
#     print(mean)


solver = EFIT(4048, 1003)

# solver.print_weight_info(print_individual_weights=False)

solver.step_reconstruction(
    # t1=0.340,t2=0.400,
    time = 0.385
)

r = solver.cal_chi2_nu()
print(r["chi2"], r["M"], r["P_eff"], r["dof"], r["chi2_nu"])
print("num_basis:", solver.plasma.num_basis, " lambda:", solver.plasma.lambda_reg)
print("singular values of A_weighted:", np.linalg.svd(solver.plasma.A_weighted, compute_uv=False))
print("column norms of A_weighted:", np.linalg.norm(solver.plasma.A_weighted, axis=0))