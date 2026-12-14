"""
Convert all directory of raw data (txt) to IMAS and save to data_io/exp_data
"""

import os
import shutil
import subprocess

mapping_path = os.path.join(
    os.path.expanduser("~"), "Projects", "TT1",
    "TT1-IMAS-Mapping", "mapping", "AB_MapExpData.py"
)

# change this to path of raw data directory
path = os.path.expanduser(
    os.path.join("~", "public", "tt1db_raw_exp")
)

# --- convert to IMAS and add data to exp_data directory ---

def cvt_IMAS(
    output_path,
    shot,
    mapping_path,
    run=1004,
    reference_shot=969,
    reference_run=1004,
    public_root=os.path.join(os.path.expanduser("~"), "public"),
):
    """
    Convert an existing TT1 experimental shot into an IMAS database.

    Parameters
    ----------
    output_path : str
        Directory where the final IMAS shot directory will be copied.
    shot : int
        Shot number.
    run : int, optional
        Run number (default: 1003).
    reference_shot : int, optional
        Reference shot containing the machine configuration.
    reference_run : int, optional
        Reference run containing the machine configuration.
    public_root : str, optional
        Root directory containing the IMAS database.

    Returns
    -------
    str
        Path to the copied IMAS directory.
    """

    # ------------------------------------------------------------------
    # Step 1: Create TT1_MD directory from the reference run
    # ------------------------------------------------------------------
    ref_run_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1_MD",
        "4",
        str(reference_shot),
        str(reference_run),
    )

    dst_run_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1_MD",
        "4",
        str(shot),
        str(run),
    )

    if not os.path.isdir(ref_run_dir):
        raise FileNotFoundError(f"Reference directory not found:\n{ref_run_dir}")

    print("Copying reference IMAS directory...")

    shutil.copytree(
        ref_run_dir,
        dst_run_dir,
        dirs_exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Run mapping script
    # ------------------------------------------------------------------
    print("Converting to .h5")

    subprocess.run(
        [
            "python",
            mapping_path,
            "--shots",
            str(shot),
        ],
        check=True,
    )

    # ------------------------------------------------------------------
    # Step 3: Copy final TT1 output
    # ------------------------------------------------------------------
    final_shot_dir = os.path.join(
        public_root,
        "imasdb",
        "TT1",
        "4",
        str(shot),
    )

    if not os.path.exists(final_shot_dir):
        raise FileNotFoundError(
            f"Expected IMAS output not found:\n{final_shot_dir}"
        )

    os.makedirs(output_path, exist_ok=True)

    dst_output = os.path.join(output_path)

    print("Copying final IMAS structure...")

    shutil.copytree(
        final_shot_dir,
        dst_output,
        dirs_exist_ok=True,
    )

    print("Done.")

    print("IMAS data saved to ", dst_output)

    return dst_output

if __name__ == '__main__':
    shots_to_cvt = [1313, 1314, 1654, 1700, 2074, 2075, 2077, 2078, 2509, 2578] # new shots (HDF)
    shots_to_cvt = shots_to_cvt + [3481, 3482, 3543, 3544, 3545, 3546, 3548, 3549, 3550] # old shots (AE)

    shots_to_cvt = [str(shot) for shot in shots_to_cvt]
    print(shots_to_cvt)
    raw_dir = [
        directory for directory in os.listdir(path) if str(directory) in shots_to_cvt
        ]

    for directory in raw_dir:
        shot_num = str(directory)

        cvt_IMAS(
            output_path=os.path.join('data_io', 'exp_data', shot_num),
            shot=shot_num,
            mapping_path=mapping_path,
        )
