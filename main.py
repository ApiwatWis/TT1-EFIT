import warnings

from core.EFIT import EFIT
from core.weight import calc_sigma_preshot

warnings.filterwarnings('ignore')

shot_num, run_num = 1641, 1003
solver = EFIT(shot_num, run_num)

solver.set_sigma(calc_sigma_preshot(solver)[0], print_weights=True)