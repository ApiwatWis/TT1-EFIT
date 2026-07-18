"""
Convert all directory of raw data (txt) to IMAS
"""

import os
from sim_data import cvt_IMAS

mapping_path = os.path.join(
    os.path.expanduser("~"), 
    "TT1-IMAS-Mapping", "mapping", "AB_MapExpData.py"
)

# change this to path of raw data directory
path = os.path.expanduser(
    os.path.join("~", "public", "tt1db_raw_exp")
)

raw_dir = [directory for directory in os.listdir(path) if str(directory).isnumeric()]

for directory in raw_dir:
    shot_num = str(directory)

    cvt_IMAS(
        output_path=os.path.join('exp_data', shot_num),
        shot=shot_num,
        mapping_path=mapping_path,
    )