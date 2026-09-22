import warnings

import numpy as np

from core.EFIT import EFIT
from core.weight import calc_sigma_preshot

warnings.filterwarnings('ignore')

shot_lst = [4049,4051]
run_lst = [1003] * len(shot_lst)

for shot_num, run_num in zip(shot_lst, run_lst):

    solver = EFIT(shot_num, run_num)

    sigma = calc_sigma_preshot(solver)[0]
    sigma = [i for i in sigma]
    sigma[-2] *= 1000.0
    sigma[-1] *= np.inf
    solver.set_sigma(sigma, print_weights=True)

    solver.series_reconstruction(
        t1=0.340,t2=0.400,
        time_step=2e-3, save_GEQDSK=False, save_hdf5=True
    )
