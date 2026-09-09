import warnings

from core.EFIT import EFIT
from core.weight import calc_sigma_preshot

warnings.filterwarnings('ignore')

shot_lst = [1641]
run_lst = [1003] * len(shot_lst)

for shot_num, run_num in zip(shot_lst, run_lst):

    solver = EFIT(shot_num, run_num)

    solver.set_sigma(calc_sigma_preshot(solver)[0], print_weights=True)

    solver.series_reconstruction(
        time_step=2e-3, save_GEQDSK=False, save_hdf5=True
    )
