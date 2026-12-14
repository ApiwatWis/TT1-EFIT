import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import os
import warnings
import pickle

import h5py
from scipy import interpolate as interp
from matplotlib.path import Path
from typing import Callable
from freeqdsk import geqdsk
from matplotlib.ticker import ScalarFormatter

from data_io.tt1_data_handling import TT1Machine
from core.green_matrix import GreenMatrixGenerator
from core.equilibrium_grid import EquilibriumGrid
from core.safety_factor import compute_q_profile, trace_surface, arc_length_segments
from core.weight import calc_sigma_preshot
from reconstruction.plasma_model import PlasmaModel
from reconstruction.extremum_solver import NewtonExtremum

# Pooled relative sigma per channel from vacuum shots (calibrationError.ipynb):
#   sigma_rel = RMS over shots of (sigma_vacuum / max|signal|)
# Used as  sigma^2 = sigma_pre^2 + (sigma_rel * |measured|)^2  in ConstraintDiagnostic.
SIGMA_REL_POOLED = {
    'flux': np.array([
        0.21025368, 0.26300428, 0.22166208, 0.3725202, 0.29981238,
    ]),
    'tangent': np.array([
        0.12924889, 0.09909389, 0.06760524, 0.04752423, 0.20822284, 2.14315128,
        0.15967444, 0.09888155, 2.80249722, 0.03849146, 0.0504139, 1.85614282,
    ]),
    'normal': np.array([
        0.04283227, 0.05028962, 0.04444208, 0.05631202, 0.9804826, 3.93097762,
        3.21382077, 0.59988497, 0.04925878, 0.03664206, 0.23555815, 0.41232873,
    ]),
}

# Error model for the magnetic probes (fitted on the HDF-active vacuum shots 2074/2077/2078/2509):
#   sigma^2 = sigma_pre^2 + (eps_c * S)^2 + (eps_f * I_f)^2
#   S   : measured probe signal       I_f : |current| of pf_currents[HDF_CURRENT_INDEX]
#   eps_c [-], eps_f [signal units / A]; sd_* = bootstrap std over shots (resampled whole shots).
# For GBPT/GBPN these replace the pooled sigma_rel entries above (flux loops still use those).
HDF_CURRENT_INDEX = 7
EPS_ADD_SD = False      # True: eps_eff = sqrt(eps^2 + sd^2), i.e. fit uncertainty added in quadrature

EPS_HDF_MODEL = {
    'GBPT': dict(
        eps_c=np.array([0.0382, 0.0248, 0.0388, 0.0236, 0.0705, 1.27, 0.172, 0.195, 0.0, 0.0561, 0.0388, 0.0679]),
        sd_c=np.array([0.0128, 0.0113, 0.00284, 0.00154, 0.00251, 0.00883, 0.0236, 0.00201, 0.987, 0.00123, 0.00221, 0.000713]),
        eps_f=np.array([1.93e-06, 1.06e-05, 2.37e-05, 0.0, 0.0, 0.000148, 0.0, 1.54e-05, 0.00013, 0.0, 0.0, 1.35e-05]),
        sd_f=np.array([7.15e-07, 1.53e-07, 4.74e-07, 0.0, 0.0, 8.66e-06, 5.97e-07, 2.07e-06, 3.85e-05, 0.0, 0.0, 1.92e-06]),
    ),
    'GBPN': dict(
        eps_c=np.array([0.0314, 0.0355, 0.044, 0.0572, 0.137, 0.662, 0.53, 1.13, 0.0796, 0.0434, 0.12, 0.284]),
        sd_c=np.array([0.000135, 0.000251, 0.00111, 0.000723, 0.00284, 0.0486, 0.021, 0.186, 0.00305, 0.000307, 0.0485, 0.00431]),
        eps_f=np.array([0.0, 0.0, 5.74e-05, 7.17e-05, 7.99e-05, 0.0, 3.7e-05, 0.000109, 7.11e-05, 5.33e-05, 5.73e-05, 3.38e-05]),
        sd_f=np.array([0.0, 0.0, 8.52e-08, 8.21e-08, 4.79e-07, 1.75e-05, 1.58e-05, 2.97e-06, 4.64e-07, 1.44e-07, 8.87e-07, 1.94e-06]),
    ),
}


def eps_hdf_model(probe_type):
    """(eps_c, eps_f) arrays for 'GBPT' or 'GBPN', with the fit sd added in quadrature if EPS_ADD_SD."""
    m = EPS_HDF_MODEL[probe_type]
    if EPS_ADD_SD:
        return np.hypot(m['eps_c'], m['sd_c']), np.hypot(m['eps_f'], m['sd_f'])
    return m['eps_c'].copy(), m['eps_f'].copy()


class EFIT:
    """
    Central class for equilibrium reconstruction that coordinates and integrates
    all subcomponents.

    The class's parameter <param> can be assigned directly with EFIT.<param> = <new_param>
    """

    class ConstraintDiagnostic:
        """
        Store necessarcy information of diagnostics used to constraints
        optimization in PlasmaModel
        """

        def __init__(self, efit):
            self.efit = efit
            self._diagnostic_used = []

            self.individual_weights = {}      # weights actually used (exclusions applied)
            self._base_weights = {}           # 1/sigma_pre as requested (no exclusions)
            self._sigma_rel = {}              # eps_c per channel: error proportional to the signal
            self._eps_f = {}                  # eps_f per channel: error proportional to |I_HDF|
            self.excluded_channels = set()    # upper-case channel names
            self.weights = np.array([], dtype=float)

            # convert raw snapshot data to _exp_signal for optimization
            self._exp_function = {}
            # calculate vacuum signal to _vac_signal
            self._vac_function = {}
            # construct response matrix
            self._response_constructor = {}

            self._exp_signal = {}
            self._vac_signal = {}

            self._num_total_diagnostic = 0
            self._num_each_diagnostic = {}

        def _add_diagnostic(
            self, name: str, weights: np.ndarray,
            exp_function: Callable,
            vac_function: Callable,
            response_constructor: Callable,
            sigma_rel: np.ndarray | None = None,
            eps_f: np.ndarray | None = None
            ):

            self._diagnostic_used.append(name)

            # relative sigma must be set before change_weights (used in weight computation)
            self._sigma_rel[name] = (
                np.zeros(len(weights)) if sigma_rel is None
                else np.asarray(sigma_rel, dtype=float).copy()
            )
            if self._sigma_rel[name].shape != (len(weights),):
                raise ValueError(
                    f"sigma_rel for {name} has shape {self._sigma_rel[name].shape}, "
                    f"expected {(len(weights),)}"
                )

            self._eps_f[name] = (
                np.zeros(len(weights)) if eps_f is None
                else np.asarray(eps_f, dtype=float).copy()
            )
            if self._eps_f[name].shape != (len(weights),):
                raise ValueError(
                    f"eps_f for {name} has shape {self._eps_f[name].shape}, "
                    f"expected {(len(weights),)}"
                )

            self.change_weights(name, weights)

            self._exp_function[name] = exp_function
            self._vac_function[name] = vac_function
            self._response_constructor[name] = response_constructor

            num_new_diagnostic = len(weights)
            self._num_total_diagnostic += num_new_diagnostic
            self._num_each_diagnostic[name] = num_new_diagnostic

            return

        def update_signal(self, name):
            self._exp_signal[name] = self._exp_function[name](self.efit.snapshot)
            self._vac_signal[name] = self._vac_function[name](self.efit.snapshot)
            # sigma depends on the measured signal -> refresh weights for this snapshot
            self.change_weights(name, self._base_weights[name])
            return

        def _exclusion_mask(self, name, n):
            """Boolean mask of length n: True where the channel of diagnostic `name` is excluded."""
            mask = np.zeros(n, dtype=bool)
            if not self.excluded_channels:
                return mask
            all_names = [c.upper() for c in self.efit.diagnostic_names]
            start = 0
            for diag in self._diagnostic_used:
                if diag == name:
                    break
                start += self._num_each_diagnostic[diag]
            for k in range(n):
                if all_names[start + k] in self.excluded_channels:
                    mask[k] = True
            return mask

        def _compute_weights(self, name):
            """
            w = 1/sigma with
                sigma^2 = sigma_pre^2 + (eps_c * |measured|)^2 + (eps_f * |I_HDF|)^2

            sigma_pre = 1/base weight. Channels with base weight 0 (e.g. Ip) or excluded
            by exclude_channels() stay at weight 0: the added terms never revive them.
            The added terms are used only once a measured signal is available.
            """
            base = self._base_weights[name]
            w = np.zeros_like(base)
            on = base > 0

            var = (1.0 / base[on]) ** 2
            measured = self._exp_signal.get(name)
            if measured is not None:
                measured = np.abs(np.asarray(measured, dtype=float))
                var = var + (self._sigma_rel[name][on] * measured[on]) ** 2
                if np.any(self._eps_f[name]):
                    i_hdf = abs(float(self.efit.snapshot['pf_currents'][HDF_CURRENT_INDEX]))
                    var = var + (self._eps_f[name][on] * i_hdf) ** 2
            w[on] = 1.0 / np.sqrt(var)

            w[self._exclusion_mask(name, len(w))] = 0.0
            return w

        def change_weights(self, name, new_weight):
            base = np.array(new_weight, dtype=float, copy=True)
            self._base_weights[name] = base

            self.individual_weights[name] = self._compute_weights(name)

            self.weights = np.concatenate(
                [self.individual_weights[d] for d in self._diagnostic_used]
            ) if self._diagnostic_used else np.array([], dtype=float)


        def exclude_channels(self, names=()):
                """
                Remove channels from the fit by setting their weight to 0 (the rows stay in the
                matrices but contribute nothing). The exclusion is stored, so it persists through
                later change_weights() calls.

                :param names: channel names as in EFIT.diagnostic_names (case-insensitive).
                    Replaces any earlier exclusion; exclude_channels([]) restores all.
                """
                all_names = [n.upper() for n in self.efit.diagnostic_names]
                wanted = {n.upper() for n in names}
                unknown = wanted - set(all_names)
                if unknown:
                    raise ValueError(
                        f"Unknown channel(s): {sorted(unknown)}. Valid: {self.efit.diagnostic_names}")

                self.excluded_channels = wanted
                for diag in self._diagnostic_used:
                    self.change_weights(diag, self._base_weights[diag])

        def _print_constraint_info(self, print_individual_weights=False):
            print()
            print('=' * 80)
            print('                 EFIT CONSTRAINT INFORMATION')
            print('=' * 80)

            if not self._diagnostic_used:
                print('No diagnostics have been added.')
                print('=' * 80)
                return

            print(f'Total number of diagnostic types : {len(self._diagnostic_used)}')
            print(f'Total number of constraints      : {self._num_total_diagnostic}')
            print(f'Total number of weights          : {len(self.weights)}')

            print('-' * 80)
            print(f'{"Diagnostic":<20} {"N constraints":>15} {"N weights":>12}')
            print('-' * 80)

            for name in self._diagnostic_used:
                num_constraints = self._num_each_diagnostic[name]
                num_weights = len(self.individual_weights[name])

                print(
                    f'{name:<20} '
                    f'{num_constraints:>15} '
                    f'{num_weights:>12}'
                )

            print('-' * 80)

            print(f'Weights shape : {self.weights.shape}')

            if print_individual_weights:
                print('\nIndividual diagnostic weights:')
                print('-' * 80)

                for name in self._diagnostic_used:
                    print(f'\n{name}:')
                    print(f'    {"Index":<10} {"Weight":>15} {"Sigma":>15}')
                    print('    ' + '-' * 42)

                    for i, weight in enumerate(self.individual_weights[name]):
                        sigma = 1.0 / weight if weight != 0 else float('inf')

                        print(
                            f'    {i:<10} '
                            f'{weight:>15.6e} '
                            f'{sigma:>15.6e}'
                        )

            print('-' * 80)
            print(f'All weights : {self.weights}')
            print('=' * 80)

    # default parameters for initialization
    def default_plasma_current_density_profile(self, R, Z, R_center, Z_center, a_minor_guess=0.10):
        """
        Define the plasma density profile in `initialize_scaled_J` as simple parabolic
        """    
        r_dist = np.sqrt((R-R_center)**2 + (Z-Z_center)**2)

        # calculate current density (parabolic inside a_minor_guess, zero outside)
        return np.where(r_dist < a_minor_guess, 1.0 - (r_dist / a_minor_guess)**2, 0.0)

    def _extract_flux_loop_pos(self, flux_loop_indices: list[int] | slice):
        flux_loop_pos = [
            (loop.position[0].r, loop.position[0].z) 
            for loop in np.array(self.tt1.magnetics.flux_loop)[self.flux_loop_indices]
            ]
        
        return np.asarray(flux_loop_pos, dtype=float)

    def _extract_bprobe_pos(self, probe_indices: list[int] | slice):
        bprobe_pos = []

        for idx in probe_indices:
            probe = self.tt1.magnetics.b_field_pol_probe[idx]
            theta_rad = probe.position.angle_pol
            bprobe_pos.append((probe.position.r, probe.position.z, theta_rad))
        
        return np.asarray(bprobe_pos, dtype=float)

    def __init__(
        self, 
        shot, run
        ):

        # TT1Machine class storing the experimental data
        self.tt1: TT1Machine = TT1Machine(shot, run)

        # Diagnostics parameters
        self.flux_loop_indices: list[int] | slice = list(range(5))
        self.probe_indices: list[int] | slice = list(range(12))

        # Computational grid
        self.grid: EquilibriumGrid = EquilibriumGrid(
            r_min=0.4, r_max=0.9, nr=64,
            z_min=-0.2, z_max=0.2, nz=64
            )

        # plasma density profile
        self.plasma_current_density_profile: Callable = self.default_plasma_current_density_profile
        self.psi_init = None

        # Machine parameters
        self.R_center_vessel: float = 0.65
        self.Z_center_vessel: float = 0.00

        # bounding mask for vacuum vessel
        # 0.20 is the minor radius mask (a_minor_mask)
        self._default_vessel_mask: np.ndarray = np.sqrt((self.grid.R - self.R_center_vessel)**2 + (self.grid.Z - self.Z_center_vessel)**2) <= 0.20
        self.vessel_mask: np.ndarray = self._default_vessel_mask


        ### instantiate required classes for calculation ###
        self.plasma = PlasmaModel(self.grid, R_center_vessel=self.R_center_vessel)
        self.gm = GreenMatrixGenerator()
        self.newton_solver = NewtonExtremum(
            psi=np.zeros((self.grid.nr, self.grid.nz)),
            grid=self.grid
        )

        ### EFIT parameters ###

        # weak constraint on g = R*B_phi along the midplane row (None = disabled). dict with keys
        # 'r_idx', 'g', 'sigma_g' (see PlasmaModel.optimize_parameters); 'It' is added automatically
        self.g_constraint: dict | None = None

        # optmization parameters
        self.max_iterations: int = 50
        self.tolerance: float = 1e-3
        self.mixing_fraction: float = 0.55

        self.noise_flux = lambda exp_flux: None
        self.noise_tangent = lambda exp_tangent: None
        self.noise_normal = lambda exp_tangent: None
        self.noise_Ip = lambda exp_Ip: None

        ### load discharg and derived parameters ###
        self.tt1.load_discharge()

        # limiters parameters
        self.lim_inner_surface_r, self.lim_inner_surface_z = self.tt1.get_inner_limiter_surface(R_center = self.R_center_vessel, Z_center=self.Z_center_vessel)

        # calculates or read existing green matrix
        self.G_plasma_matrix = self.plasma.get_plasma_response(self.gm)

        ### Derived parametes ###
        self.flux_pos =  self._extract_flux_loop_pos(self.flux_loop_indices)
        self.bprobe_pos = self._extract_bprobe_pos(self.probe_indices)
        self.plasma.bprobe_pos = self.bprobe_pos

        ### Further parameters to be assigned during execution ###
        self.snapshot: dict = None
        self._current_time: float = None # for updating snapshot and diagnostics

        # flux loops
        self.vac_loops: np.ndarray = None
        self.G_flux: np.ndarray = None
        
        # vacuum flux
        G_coils_path = os.path.join(
            "core",
            "computed_green",
            "G_coils_matrix",
            f"{self.tt1.shot}_{self.grid.nr}x{self.grid.nz}.pkl"
        )

        if os.path.exists(G_coils_path):
            print(f'loading {G_coils_path}')
            with open(G_coils_path, "rb") as f:
                self.G_coils_matrix = pickle.load(f)
        else:
            print(f'{G_coils_path} does not exist. Start computing...')
            self.G_coils_matrix = self._cal_G_pf_grid()
            with open(G_coils_path, "wb") as f:
                pickle.dump(self.G_coils_matrix, f)
            
        self.psi_coils: np.ndarray = None

        # total flux
        self.psi_i_plasma:np.ndarray = None

        # magnetic probes
        self.G_bprobe: np.ndarray = None
        self.vac_tangent: np.ndarray = None
        self.vac_normal: np.ndarray = None

        # magnetic probes calibration coeffs for It
        self._calibration_tangent = np.array([
            1.30033E-07, 2.69785E-06, 4.59026E-06, 7.44631E-06, 7.72376E-06, -2.39202E-06, 
            -6.88199E-07, -5.59296E-06, -6.88533E-06, -7.66234E-06, 2.92252E-05, 1.2445E-05
        ])

        self._calibration_normal = np.array([
            1.123733E-05, 1.122931E-05, 1.210495E-05, 1.145349E-05,8.446227E-06, -5.782364E-07,
            -2.774353E-06, 2.727578E-06, 1.008613E-05, 1.246334E-05, -1.864062E-06, -1.498169E-06
        ])

        # current density
        self.J_phi_scaled: np.ndarray = None
        self.J_phi_scaled_init: np.ndarray = None

        # flux edge
        self.psi_edge: float = None

        # diagnostic names
        self.diagnostic_names = (
            [self.tt1.magnetics.flux_loop[i].identifier.upper() for i in range(5)]
            + [self.tt1.magnetics.b_field_pol_probe[i].identifier.upper() for i in range(12)]
            + [self.tt1.magnetics.b_field_tor_probe[i].identifier.upper() for i in range(12)]
            + ["Ip"]
        )

        self.diagnostic_used = [
            'flux_loops', 'b_tangential', 'b_normal', 'Ip'
        ]

        # index of nearest R grid for HCN line of sight
        hcn_r = [h.position1.r for h in self.tt1.interferometer.hcns]
        self.i_hcn = [np.abs(self.grid.r_1d - r).argmin() for r in hcn_r]

        # --- fraction conversion for HCN validation ---

        # fraction assumption to convert Te to T
        self.Te_T = 4.248
        # fraction assumption to convert n to ne
        self.ne_n = 3.622
        # 1/(c_n*c_T)
        self.C = 0.06941070254630827

        self.hcn_chord_length = 0.8

        # internal attributes
        self._exp_signal = {}
        self._vac_signal = {}
        self._response_constructor = {
            'flux_loops': self._build_flux_response,
            'b_tangential': self._build_tangential_response,
            'b_normal': self._build_normal_response,
            'Ip': self._build_ip_response
        }

        # setup weights
        # sigma indices => sigma_flux, sigma_tangent, sigma_normal, sigma_Ip
        sigma = calc_sigma_preshot(self)[0]
        # self.set_sigma(sigma, print_weights=False)

        # setup constraint class
        self.constraint = self.ConstraintDiagnostic(self)

        self.constraint._add_diagnostic(
            name = 'flux_loops',
            weights = 1/sigma[0],
            exp_function = (
                lambda snapshot: -1 * np.asarray(snapshot["flux_loops"])[self.flux_loop_indices]
                ),
            vac_function = lambda *_ : self.vac_loops,
            response_constructor = self._build_flux_response,
            sigma_rel = np.asarray(SIGMA_REL_POOLED['flux'])[self.flux_loop_indices]
            )
        self.constraint._add_diagnostic(
            name = 'b_tangential',
            weights = 1/sigma[1],
            exp_function = (
                lambda snapshot: np.asarray(snapshot["b_tangential"])[self.probe_indices]
            ),
            vac_function = lambda *_ : self.vac_tangent,
            response_constructor = self._build_tangential_response,
            sigma_rel = eps_hdf_model('GBPT')[0][self.probe_indices],
            eps_f = eps_hdf_model('GBPT')[1][self.probe_indices]
        )
        self.constraint._add_diagnostic(
            name = 'b_normal',
            weights = 1/sigma[2],
            exp_function = (
                lambda snapshot: np.asarray(snapshot["b_normal"])[self.probe_indices]
            ),
            vac_function = lambda *_ : self.vac_normal,
            response_constructor = self._build_normal_response,
            sigma_rel = eps_hdf_model('GBPN')[0][self.probe_indices],
            eps_f = eps_hdf_model('GBPN')[1][self.probe_indices]
        )
        self.constraint._add_diagnostic(
            name = 'Ip',
            weights = [0],
            exp_function = (
                lambda snapshot: np.asarray([snapshot["Ip"][0]])
            ),
            vac_function = lambda *_ : 0, # assume ip not affected by vaccum signal
            response_constructor = self._build_ip_response
        )

        # XXX: manual weight setting for manuscript add setting in GUI in futureT']
        if self.tt1.shot == 1641:
            self.constraint.exclude_channels(
                ['GBP11T'] + ['GBP11N']
            )

        elif self.tt1.shot == 4048:
            self.constraint.exclude_channels(
                [f'FL{i}' for i in range(5)] + 
                ['GBP5T', 'GBP6T', 'GBP11T','GBP12T'] + ['GBP5N', 'GBP6N', 'GBP11N','GBP12N']
            )

    def print_weight_info(self, print_individual_weights=False):
        self.constraint._print_constraint_info(print_individual_weights)

    def load_snapshot(self, time:float) -> None:
        """
        load experimental data at time 't' into snapshot 
        !Must be executed before equilibrium reconstruction!

        :param time: time in seconds to load experimental data from TT1Machine obejct
        """

        self._current_time = time
        self.snapshot = self.tt1.get_snapshot(time)
        return self.snapshot

    def update_params(
        self, 
        new_time=None, 
        ):
        """
        Update all required parameters before Equilibrium reconstructions
        """

        if new_time is not None and self._current_time != new_time:
            self._current_time = new_time
            self.snapshot = self.load_snapshot(new_time)
            self.psi_coils = self.cal_psi_pf_grid()
            self.vac_loops = self.cal_psi_pf_loops()
            self.vac_tangent = self._cal_b_pf_bprobe(projection='GBPT')
            self.vac_normal = self._cal_b_pf_bprobe(projection='GBPN')

        return
    
    def _get_pf_geometry(self):
        """
        Cached PF coil geometry: list of (elem_r, elem_z, turns) per coil.
        """
        if getattr(self, "_pf_geometry", None) is None:
            self._pf_geometry = [
                (
                    np.array([e.r for e in coil.element], dtype=float),
                    np.array([e.z for e in coil.element], dtype=float),
                    np.abs(float(coil.turns)),
                )
                for coil in self.tt1.pf_active.coil
            ]
        return self._pf_geometry

    ### Functions to build response matrix in PlasmaModel ###

    ## flux loops response matrix constructor ##
    def _build_flux_response(self, basis, flux_loop_idx, *_):
        return np.sum(
            self.G_flux[flux_loop_idx] * basis * self.grid.dA
        )

    ## Magnetic probes projection function ##

    def _tangent_projection(self, g_br, g_bz, theta):
        return (g_br * np.cos(theta)) - (g_bz * np.sin(theta))

    def _normal_projection(self, g_br, g_bz, theta):
        return ((-g_br * np.sin(theta)) - (g_bz * np.cos(theta))) * -1

    def _projection_helper(self, basis, probe_idx, projection_function):
        theta = self.bprobe_pos[probe_idx][-1]
        return np.sum(
            projection_function(
                self.G_bprobe[probe_idx][...,0],
                self.G_bprobe[probe_idx][...,1],
                theta
            ) * basis * self.grid.dA
        )

    ## Magnetic probes response matrix constructor ##
    def _build_tangential_response(self, basis, probe_idx, *_):
        return self._projection_helper(basis, probe_idx, self._tangent_projection)

    def _build_normal_response(self, basis, probe_idx, *_):
        return self._projection_helper(basis, probe_idx, self._normal_projection)

    ## Ip response matrix constructor ##
    def _build_ip_response(self, basis, *_):
        # use polymorphism (*_) becuase PlasmaModel call it with
        # _build_ip_response(basis, i) same as other constructors
        return np.sum(basis*self.grid.dA)

    ### Flux loops ###
    def _cal_G_pf_grid(self):
        """
        Green matrix to psi on computational grid caused by magnetic coils
        """
        # --- Pre-compute PF Coils Green's Matrix ---
        geometry = self._get_pf_geometry()
        self.G_coils_matrix = np.zeros((len(geometry), self.grid.nr, self.grid.nz))
 
        R_d = np.asarray(self.grid.r_1d, dtype=float)[None, :, None]
        z_d = np.asarray(self.grid.z_1d, dtype=float)[None, None, :]
 
        for pf_i, (elem_r, elem_z, turns) in enumerate(
                tqdm(geometry, desc="Precomputing PF Coils Response Matrix")
        ):
            # (n_elem, nr, nz) in one broadcast call, then sum over the coil's elements
            g_psi = self.gm.psi_green(elem_r[:, None, None], elem_z[:, None, None], R_d, z_d)
            self.G_coils_matrix[pf_i] = g_psi.sum(axis=0) * turns
 
        print("PF Coils Response Matrix Precomputation Complete!")
        return self.G_coils_matrix

    def cal_psi_pf_grid(self):
        """
        Calculate contribution from the machine's coils to the poloidal flux (psi)
        """
        if self.G_coils_matrix is None: self.G_coils_matrix = self._cal_G_pf_grid()

        num_pf_coils = len(self.tt1.pf_active.coil)
        currents_array = np.array(self.snapshot['pf_currents'][:num_pf_coils])

        self.psi_coils = np.tensordot(currents_array, self.G_coils_matrix, axes=([0], [0]))
        
        return self.psi_coils

    def cal_psi_pf_loops(self):
        r"""
        Calculate the flux loop measurements (:math:`\Psi_{\mathrm{pf}}`) caused by the vacuum signal.

        The measurement is computed as

        .. math::

            \Psi_{\mathrm{pf}} = \psi \times I_s \times N \times 2\pi

        where

        - :math:`\psi` is the vacuum flux per radian,
        - :math:`I_s` is the signal current,
        - :math:`N` is the number of turns.

        Note:
            The factor :math:`2\pi` converts the flux from a per-radian quantity to the
            total flux over a full revolution.
        """

        def _cal_vac_loop_matrix():
            'Green function of flux loops * turns * 2pi'
            geometry = self._get_pf_geometry()
            R_d, z_d = self.flux_pos[:,0], self.flux_pos[:,1]

            M = np.zeros((len(self.flux_pos), len(geometry)))
            for pf_i, (elem_r, elem_z, turns) in enumerate(geometry):
                g_psi = self.gm.psi_green(elem_r[None, :], elem_z[None, :], R_d[:,None], z_d[:,None])

                M[:, pf_i] = g_psi.sum(axis=1) * turns * 2 * np.pi
            return M

        if not hasattr(self, '_vac_loop_matrix'):
            self._vac_loop_matrix = _cal_vac_loop_matrix()

        num_pf_coils = len(self.tt1.pf_active.coil)
        currents_array = np.asarray(
            self.snapshot['pf_currents'][:num_pf_coils], dtype=float
        )

        self.vac_loops = self._vac_loop_matrix @ currents_array

        return self.vac_loops

    def _cal_G_plasma_loops(self):
        r"""
        Calculate the Green's function matrix for flux loop measurements due to the
        plasma current.

        The Green's matrix is computed as

        .. math::

            G_{\mathrm{flux}}(R, Z)
            =
            G_{\psi}(R, Z; R_d, Z_d)\, 2\pi,

        where

        - :math:`G_{\psi}` is the Green's function for the poloidal flux per radian,
        - :math:`(R, Z)` is a plasma grid point,
        - :math:`(R_d, Z_d)` is the flux loop location.

        The resulting matrix maps the plasma current distribution to the magnetic
        flux measured by each flux loop.

        Note:
            The factor :math:`2\pi` converts the Green's function from a per-radian
            quantity to the total flux over one complete toroidal revolution.
        """

        self.G_flux = np.zeros((len(self.flux_pos), self.grid.nr, self.grid.nz))
        
        R_s = np.asarray(self.grid.r_1d, dtype=float)[:, None]
        z_s = np.asarray(self.grid.z_1d, dtype=float)[None, :]

        for k, (R_d, z_d) in enumerate(self.flux_pos):
            self.G_flux[k] = 2 * np.pi * self.gm.psi_green(
                R_s, z_s,
                R_d, z_d
            )
            
        return self.G_flux

    ### Magnetic probes ###

    def _cal_b_pf_bprobe(self, projection):
        """
        Calculate vacuum magnetic field at each magnetic probes caused by magnetic coils
        """

        # function to calculate G matrix of b probe projection * turns
        def _cal_vac_b(projection_function):
            geometry = self._get_pf_geometry()

            R_d = self.bprobe_pos[:,0]
            z_d = self.bprobe_pos[:,1]
            theta = self.bprobe_pos[:,2]

            M = np.zeros((len(self.bprobe_pos), len(geometry)))
            for pf_i, (elem_r, elem_z, turns) in enumerate(geometry):
                g_br, g_bz = self.gm.b_field_green(
                    elem_r[None, :], elem_z[None, :], 
                    R_d[:, None], z_d[:, None]
                    )

                b_proj = projection_function(g_br, g_bz, theta[:, None])
                M[:, pf_i] = b_proj.sum(axis=1) * turns

            return M

        # region assign projection of function
        projection = projection.upper()
        if projection == 'GBPT':
            projection_function = self._tangent_projection
            calibration_coeff = self._calibration_tangent

        elif projection == 'GBPN':
            projection_function = self._normal_projection
            calibration_coeff = self._calibration_normal

        else: raise ValueError('Unknown projection: Choose GBPT or GBPN')

        # endregion

        # calculate vacuum signal
        if not hasattr(self, '_vac_bprobe_matrices'):
            self._vac_bprobe_matrices = {}

        if projection not in self._vac_bprobe_matrices:
            self._vac_bprobe_matrices[projection] = _cal_vac_b(projection_function)
            # # NOTE: somehow this improves GBPN results
            # if projection == 'GBPN':
            #     self._vac_bprobe_matrices[projection][..., 7:] *= -1

        num_pf_coils = len(self.tt1.pf_active.coil)
        currents_array = np.asarray(self.snapshot['pf_currents'][:num_pf_coils], dtype=float)

        vac_signal = self._vac_bprobe_matrices[projection] @ currents_array

        # add effect of toroidal field coil
        vac_signal += calibration_coeff[self.probe_indices] * self.snapshot['It']

        return vac_signal
    
    def _cal_G_plasma_bprobe(self):
        """
        Calculate Green matrix of specified magnetic probes with plasma on computational grid
        as current source
        """
        self.G_bprobe = np.zeros((len(self.bprobe_pos), self.grid.nr, self.grid.nz, 2))

        R_s = np.asarray(self.grid.r_1d, dtype=float)[:, None]
        z_s = np.asarray(self.grid.z_1d, dtype=float)[None, :]

        for k, (R_d, z_d, *_) in enumerate(self.bprobe_pos):
            g_br, g_bz = self.gm.b_field_green(
                R_s, z_s,
                R_d, z_d
            )

            self.G_bprobe[k, ..., 0] = g_br
            self.G_bprobe[k, ..., 1] = g_bz

        return self.G_bprobe

    ### Plasma density profile J ###
    def initialize_scaled_J(self, R_center, Z_center, Ip_scale = 40e3):
        """
        Initialize plasma current density profile on the computational grid using experimental data and defined profile_funciton
        """
        # calculate current density profile on the whole grid at once
        # (plasma_current_density_profile must accept 2-D arrays R, Z)
        J_phi_initial = self.plasma_current_density_profile(
            R=self.grid.R, Z=self.grid.Z, R_center=R_center, Z_center=Z_center
        )

        # scale current density according to measured plasma current from Rogowski coil
        self.J_phi_scaled = self.plasma.scale_current_to_measured_Ip(J_phi_initial, self.grid.dr, self.grid.dz, Ip_scale)
        self.J_phi_scaled_init = self.J_phi_scaled
        return self.J_phi_scaled

    def _cal_loss(self):
        return np.sum((self.plasma.b_weighted - self.plasma.A_weighted @ self.plasma.U)**2)

    def cal_chi2(self):
        """
        Data misfit of the converged equilibrium (Tikhonov and g/P rows excluded).

            chi2_j = (w_j * (m_j - c_j))**2,   w_j = 1/sigma_j = constraint.weights

        Channels with weight 0 (currently Ip) are not fitted: they are left out
        of chi2, of M, and of the per-channel dicts.

        Returns dict with:
            chi2            total chi2
            M               number of fitted channels (weight > 0)
            chi2_each       {channel: chi2_j}
            residual_norm   {channel: (m_j - c_j)/sigma_j}  (signed, for bad-probe checks)
        """
        m = np.asarray(self.plasma.b_vector, dtype=float)
        c = np.asarray(self.plasma.A @ self.plasma.U, dtype=float)
        w = np.asarray(self.constraint.weights, dtype=float)
        names = self.diagnostic_names

        if not (m.shape == c.shape == w.shape == (len(names),)):
            raise ValueError(
                f"Shape mismatch: b_vector {m.shape}, A@U {c.shape}, "
                f"weights {w.shape}, diagnostic_names {len(names)}"
            )

        r = w * (m - c)
        fitted = w > 0

        return {
            "chi2": float(np.sum(r[fitted] ** 2)),
            "M": int(fitted.sum()),
            "chi2_each": {n: float(r[i] ** 2) for i, n in enumerate(names) if fitted[i]},
            "residual_norm": {n: float(r[i]) for i, n in enumerate(names) if fitted[i]},
        }

    def cal_chi2_nu(self):
        """
        Reduced chi-squared: chi2 / (M - P_eff), using the last solve (last Picard iteration).

        P_eff = tr[ A_w (A_w^T A_w + lambda^2 L^T L)^-1 A_w^T ], computed stably from the
        QR factorisation of the stacked matrix A_reg = [A_w; lambda L]: with A_reg = Q R,
        the data-row hat matrix is Q1 Q1^T (Q1 = first M rows of Q), so P_eff = ||Q1||_F^2.
        For L = I this equals sum_k s_k^2 / (s_k^2 + lambda^2) over the singular values
        of A_w, as in the letter; for lambda = 0 it equals the number of coefficients P.
        """
        res = self.cal_chi2()

        pm = self.plasma
        A_w = np.asarray(pm.A_weighted, dtype=float)
        L = np.asarray(pm.L, dtype=float)

        A_reg = np.vstack([A_w, pm.lambda_reg * L])
        Q, _ = np.linalg.qr(A_reg, mode='reduced')
        p_eff = float(np.sum(Q[:A_w.shape[0], :] ** 2))

        dof = res["M"] - p_eff
        if dof <= 0:
            raise ValueError(f"Non-positive degrees of freedom: M={res['M']}, P_eff={p_eff}")

        res["P_eff"] = p_eff
        res["dof"] = dof
        res["chi2_nu"] = res["chi2"] / dof
        return res

    def _normalize_flux(self):
        # Determine psi_axis and psi_edge for normalization
        # Determine geometry from the CURRENT total flux (plasma self-field + vacuum/coil field).
        # NOTE: vertical (and to a lesser extent radial) equilibrium position is set by the
        # coil field balancing the plasma current, not by the plasma's self-field alone, so
        # psi_axis/psi_edge/the plasma mask MUST be computed from the total field or the
        # reconstruction has no way to see displacement (especially in Z).
        self.psi_total = self.psi_i_plasma + self.psi_coils

        psi_total_masked = np.where(self.vessel_mask, self.psi_total, np.inf)
        self.psi_axis = np.min(psi_total_masked)

        self.psi_edge = self.cal_psi_edge()

        # Safeguard: If plasma vanishes entirely, force a tiny gradient so SVD doesn't crash
        if self.psi_axis >= self.psi_edge:   
            self.psi_axis = self.psi_edge - 1e-4

        # normalize using total flux
        return self.plasma.calc_normalized_flux(self.psi_total, self.psi_axis, self.psi_edge), self.psi_axis, self.psi_edge

    def cal_psi_edge(self, psi_total = None):
        psi_total = self.psi_total if psi_total is None else psi_total

        psi_interp = interp.RegularGridInterpolator((self.grid.r_1d, self.grid.z_1d), psi_total)
        psi_at_limiter = psi_interp((self.lim_inner_surface_r, self.lim_inner_surface_z))    
        self.psi_edge = np.min(psi_at_limiter)  
        return self.psi_edge

    def cal_J_centroid(self):
        """
        Current centroid, volume-weighted (dV = 2π R dA), inside the plasma:
            R_c = ∫ J R² dA / ∫ J R dA,   Z_c = ∫ J R Z dA / ∫ J R dA
        """
        m = self.plasma.inside_plasma
        dA = self.grid.dA
        J = self.J_phi_scaled[m]
        R = self.grid.R[m]
        Z = self.grid.Z[m]

        d = np.sum(J * R) * dA
        R_cen = np.sum(J * R * R) * dA / d
        Z_cen = np.sum(J * R * Z) * dA / d

        return R_cen, Z_cen
    
    def cal_J_centroid_sigma(self):
        m = self.plasma.inside_plasma
        dA = self.grid.dA
        J = self.J_phi_scaled[m]
        R, Z = self.grid.R[m], self.grid.Z[m]

        d = np.sum(J * R) * dA
        R_c, Z_c = self.cal_J_centroid()

        gR = R * (R - R_c) * dA / d                      # dR_c/dJ_i
        gZ = R * (Z - Z_c) * dA / d                      # dZ_c/dJ_i

        H_in = self.plasma.calc_coeff_jacobian().reshape(self.grid.nr * self.grid.nz, -1)[m.ravel()]
        aR, aZ = gR @ H_in, gZ @ H_in                    # dR_c/dU, dZ_c/dU  (K,)

        C = self.cov_u
        return np.sqrt(max(aR @ C @ aR, 0.0)), np.sqrt(max(aZ @ C @ aZ, 0.0))
    
    ### Main picard optimizer function ###
    def picard_optimization(self, prev_R, prev_Z,verbose = True, save_path = None):

        # --- prepare parameters ---
        if self.psi_coils is None: self.psi_coils = self.cal_psi_pf_grid()
        if self.vac_loops is None: self.vac_loops = self.cal_psi_pf_loops()
        if self.G_flux is None: self.G_flux = self._cal_G_plasma_loops()
        if self.G_bprobe is None: self.G_bprobe = self._cal_G_plasma_bprobe()
        if self.vac_tangent is None: self.vac_tangent = self._cal_b_pf_bprobe(projection='GBPT')
        if self.vac_normal is None: self.vac_normal = self._cal_b_pf_bprobe(projection='GBPN')

        if self.J_phi_scaled_init is None:
            self.J_phi_scaled_init = self.initialize_scaled_J(prev_R, prev_Z)

        # --- extract experimental and vacuum data ---
        for diagnostic in self.constraint._diagnostic_used:
            self.constraint.update_signal(diagnostic)

        g_constraint = None
        if self.g_constraint is not None:
            g_constraint = {**self.g_constraint, 'It': self.snapshot["It"]}

        # --- Picard Optimization ---

        # dictionary to store optmization history
        history_dict = {}
        def append_dict_helper(key, value):
            if key not in history_dict: history_dict[key] = [value]
            else: history_dict[key].append(value)

        if self.psi_init is None:
            psi_plasma = self.plasma.calc_plasma_flux(self.J_phi_scaled_init, self.G_plasma_matrix)
            self.psi_init = psi_plasma.copy()
        else:
            psi_plasma = self.psi_init.copy()

        # superposition the vacuum flux and plasma flux
        self.psi_i_plasma = psi_plasma

        prev_delta_psi = np.inf
        for iteration in range(self.max_iterations):
            psi_total_n, psi_axis, psi_edge = self._normalize_flux()

            # Optimize plasma parameters (alpha, beta) to minimize the combined error
            # using weighted SVD

            params = self.plasma.optimize_parameters(
                psi_total_n, 
                self.constraint,
                # --- optional weak g constraint ---
                g_constraint=g_constraint,
            )


            opt_alpha = [params[f'alpha{i+1}'] for i in range(self.plasma.num_pressure_basis)]
            opt_beta = [params[f'beta{i+1}'] for i in range(self.plasma.num_toroidal_basis)]

            # calculate residual
            res = self.cal_chi2_nu()['chi2_nu']

            J_phi_new = self.plasma.calc_current_density(
                self.grid.R, psi_total_n, params
            )

            psi_plasma_new = self.plasma.calc_plasma_flux(J_phi_new, self.G_plasma_matrix)
            psi_i_plasma_new = psi_plasma_new
            
            delta_psi_ = np.linalg.norm(psi_i_plasma_new - self.psi_i_plasma)

            if delta_psi_ > prev_delta_psi * 10:
                if verbose:
                    print(f"100x delta_psi increased ({prev_delta_psi:.4e} -> {delta_psi_:.4e}), stopping at iteration {iteration}")
                # break
            prev_delta_psi = delta_psi_
                
            # Update for next iteration
            self.psi_i_plasma = (self.mixing_fraction * psi_i_plasma_new) + ((1.0 - self.mixing_fraction) * self.psi_i_plasma)
            self.J_phi_scaled = J_phi_new

            # Extract macroscopic parameters for monitoring
            # (use total flux -- plasma self-field + coil field -- so the located axis
            # reflects the actual equilibrium position, not just where the current was seeded)
            macro_quant = self.plasma.get_macroscopic_parameters(
                psi_i_plasma_new + self.psi_coils, psi_edge
            )

            # calculate change in norm of psi from last iteration    

            # store in history
            self.J_Rc, self.J_Zc = self.cal_J_centroid()
            params = {
                "psi_axis": psi_axis,
                "R_center": macro_quant["R_axis"], "Z_center": macro_quant["Z_axis"],
                "a_minor": macro_quant["a_minor"],
                "J_R_center": self.J_Rc,
                "J_Z_center": self.J_Zc,
                "delta_psi": delta_psi_,
                "residual": res,
                **{f'opt_alpha{i+1}': params[f'alpha{i+1}'] for i in range(self.plasma.num_pressure_basis)},
                **{f'opt_beta{i+1}': params[f'beta{i+1}'] for i in range(self.plasma.num_toroidal_basis)},
            }
            for k, v in params.items(): append_dict_helper(k, v)
            
            if delta_psi_ < self.tolerance:
                if verbose:
                    print(f"Convergence achieved at iteration {iteration} with delta_psi {delta_psi_:.4e}")
                break

                
            if verbose:
                width = 12

                if iteration == 0:
                    print(" | ".join(
                        f"{s:<{width}}" for s in (
                            ["Iteration", "psi_axis"]
                            + [f"alpha{i+1}" for i in range(self.plasma.num_pressure_basis)]
                            + [f"beta{i+1}" for i in range(self.plasma.num_toroidal_basis)]
                            + ["delta_psi"]
                        )
                    ))

                print(" | ".join(
                    f"{s:<{width}}" for s in (
                        [f"{iteration:02d}", f"{psi_axis:.4e}"]
                        + [f"{a:.2e}" for a in opt_alpha]
                        + [f"{b:.2e}" for b in opt_beta]
                        + [f"{delta_psi_:.4e}"]
                    )
                ))
                    
            if save_path is not None:
                fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), constrained_layout=True)

                # J_phi_scaled
                pcm0 = ax[0].pcolormesh(
                    self.grid.R,
                    self.grid.Z,
                    self.J_phi_scaled,
                    shading="auto",
                    cmap="viridis",
                )
                ax[0].set_title(r"$J_\phi$")
                ax[0].set_xlabel("R")
                ax[0].set_ylabel("Z")
                fig.colorbar(pcm0, ax=ax[0], label=r"$J_\phi$")

                # psi_i_plasma
                pcm1 = ax[1].pcolormesh(
                    self.grid.R,
                    self.grid.Z,
                    self.psi_i_plasma,
                    shading="auto",
                    cmap="viridis",
                )
                ax[1].set_title(r"$\psi_{\mathrm{plasma}}$")
                ax[1].set_xlabel("R")
                ax[1].set_ylabel("Z")
                fig.colorbar(pcm1, ax=ax[1], label=r"$\psi_{\mathrm{plasma}}$")

                plt.savefig(os.path.join(save_path, str(iteration)))
                plt.close(fig)

        # add iterations to history dict
        history_dict["iteration"] = np.arange(0, iteration+1, 1)
        self.psi_total = self.psi_i_plasma + self.psi_coils

        # use final J as initial guess for future
        # self.J_phi_scaled_init = self.J_phi_scaled
        self.psi_n, *_ = self._normalize_flux()

        self.ip_reconstruct = (self.plasma.A @ self.plasma.U)[-1]

        return history_dict

    def axis_in_vessel(self, R, Z):
        displacement = np.sqrt(
            (R - self.R_center_vessel) ** 2 +
            (Z - self.Z_center_vessel) ** 2
        )
        return displacement < 0.20 # minor radius of TT1 TODO: prevent hard code

    def export_hdf5(self, filename):
        with h5py.File(filename, 'a') as f:
            shot = f.require_group(f'shots/{self.tt1.shot}')

            data = {
                **self.plasma_disp,
                **self.opt_signal,
                **self.plasma_signal,
                **self.n_line_signal,
                **self.residual_norm,
            }

            for name, values in data.items():
                if name in shot: del shot[name]
                shot.create_dataset(name, data=np.asarray(values))

    def series_reconstruction(
            self, 
            t1=None, t2=None,
            time_step=2e-3,
            save_GEQDSK=False,
            save_hdf5=None,
            ):
        #TODO: keep only linAlgError == False
        # calculate discharge time and end

        if t1 == None or t2 == None:
            self.t1, self.t2 = self.tt1.get_discharge_time()
            time_series = np.arange(self.t1,self.t2,time_step)
            self.time_series = time_series

        else:
            self.t1 = t1
            self.t2 = t2
            time_series = np.arange(self.t1,self.t2, time_step)

        # plasma displacement result
        disp_quantity = [
            'R_axis', 'Z_axis', 'a_minor',
            'R_err', 'Z_err',
            'J_Rc', 'J_Zc',
            'J_Rc_err', 'J_Zc_err',
            'beta', 'li', 'Shafranov Lambda',
            'beta_err', 'li_err', 'Lambda_err',
            'chi2', 'chi2_nu', 'P_eff', 'M_fit'
        ]

        signal_names = [
            *(f"FL{i}" for i in range(5)),
            *(f"GBP{i+1}T" for i in range(12)),
            *(f"GBP{i+1}N" for i in range(12)),
            "Ip",
        ]

        n_line_names = [
            *(f'n{i+1}_line' for i in range(len(self.i_hcn))),
            *(f'n{i+1}_line_SEM' for i in range(len(self.i_hcn)))
            ]

        plasma_disp = np.empty((len(time_series), len(disp_quantity)))
        opt_signal = np.empty((len(time_series), len(signal_names)))
        plasma_signal = np.empty_like(opt_signal)
        residual_norm = np.full((len(time_series), len(self.diagnostic_names)), np.nan)
        n_line_signal = np.empty((len(time_series), len(self.i_hcn)*2))

        # reconstruction time loop
        prev_R, prev_Z = 0.65, 0.0
        for i, t in enumerate(tqdm(time_series, desc=f'shot: {self.tt1.shot}')):
            self.psi_init = None
            self.update_params(new_time=t)

            if not self.axis_in_vessel(prev_R, prev_Z):
                print(f'displacement at {time_series[i]} is outside of vessel. Reinitializing!')
                self.J_phi_scaled_init = self.initialize_scaled_J(prev_R, prev_Z)

            self.step_reconstruction(
                time=t,
                prev_R=prev_R,
                prev_Z=prev_Z,
                save_GEQDSK=save_GEQDSK
            )

            if self.delta_psi_record[-1] > self.tolerance:
                print(f'Unconverged solution at {t=} s. Reinitializing!')
                self.J_phi_scaled_init = self.initialize_scaled_J(prev_R, prev_Z)

            prev_R, prev_Z = self.R_axis, self.Z_axis

            # Record results

            chi = self.cal_chi2_nu()

            plasma_disp[i] = [
                self.R_axis, self.Z_axis, self.a_minor, self.R_err, self.Z_err, 
                self.J_Rc, self.J_Zc, self.J_Rc_err, self.J_Zc_err,
                self.beta, self.li, self.Lambda_virial,
                self.beta_err, self.li_err, self.Lambda_virial_err,
                chi['chi2'], chi['chi2_nu'], chi['P_eff'], chi['M']
            ]
            residual_norm[i] = [
                chi['residual_norm'].get(n, np.nan) for n in self.diagnostic_names
            ]
            opt_signal[i] = self.plasma.A @ self.plasma.U
            plasma_signal[i] = self.plasma.b_vector
            n_line_signal[i] = np.concatenate((self.n_line, self.n_line_SEM))

            self.J_phi_scaled_init = self.J_phi_scaled

        # convert signal to dict
        def cvt_dict_helper(keys, values):
            d = {name: signal for name, signal in zip(keys, values.T)}
            d['time'] = time_series
            return d

        self.plasma_disp = cvt_dict_helper(disp_quantity, plasma_disp)
        self.opt_signal = cvt_dict_helper(
            [key +'_opt' for key in signal_names], 
            opt_signal
            )
        self.plasma_signal = cvt_dict_helper(
            [key + '_plasma' for key in signal_names], 
            plasma_signal
            )
        self.n_line_signal = cvt_dict_helper(n_line_names, n_line_signal)
        self.residual_norm = cvt_dict_helper(
            [name + '_residual' for name in self.diagnostic_names],
            residual_norm
        )

        if save_hdf5:
            hdf5_dir = os.path.join('results', 'shots', str(self.tt1.shot), 'hdf5')
            os.makedirs(hdf5_dir, exist_ok=True)
            self.export_hdf5(filename=os.path.join(hdf5_dir, f'{self.tt1.shot}.h5'))

        return

    def _reconstruction_pipeline(self,time,prev_R, prev_Z):
        def set_basis_and_regularization(n_pressure, n_toroidal, L, lambda_reg):
            self.plasma.L = L; self.plasma.lambda_reg = lambda_reg

            self.plasma.set_basis(
                pressure_basis=[
                    lambda R_in, psi_in, i=i: R_in * psi_in**i 
                    for i in range(1,n_pressure+1)
                ],
                toroidal_basis=[
                    lambda R_in, psi_in, i=i: 1/(self.plasma.mu0*R_in) * psi_in**i
                    for i in range(1,n_toroidal+1)
                ]
            )

        self.update_params(new_time=time)

        # Stage 1: second-order solver
        set_basis_and_regularization(
            n_pressure=2, n_toroidal=1, L=np.diag(np.ones(3)), lambda_reg=1e-11
        )
        first_hist = self.picard_optimization(prev_R, prev_Z, verbose=False)
        self.first_num_iteration = len(first_hist['delta_psi'])

        # Use stage 1 result as initial guess for stage 2
        self.J_phi_scaled_init = self.J_phi_scaled

        # Stage 2: first-order
        self.psi_init = None
        set_basis_and_regularization(
            n_pressure=1, n_toroidal=1, L=np.diag(np.ones(2)), lambda_reg=0
        )
        second_hist = self.picard_optimization(prev_R, prev_Z, verbose=False)
        self.second_num_iteration = len(second_hist['delta_psi'])

        # combine optimization history (neglect coeff)
        combined_hist = {}
        for k in first_hist.keys():
            if ('alpha' in k) or ('beta' in k): continue
            combined_hist[k] = np.concatenate((first_hist[k], second_hist[k]))

        return combined_hist

    def cal_n_e_line_average(self):
        n_e_profile = self.cal_n_e_profile()
        return self.cal_line_integrated(n_e_profile)

    def _record_quantities(self, reconstruction_history):
        # region --- Helper functions ---
        def _cal_axis():
            self.newton_solver.update_psi(self.psi_total)
            R0 = reconstruction_history['R_center'][-1]
            Z0 = reconstruction_history['Z_center'][-1]

            R_axis, Z_axis = self.newton_solver.find_extremum(X0=(R0,Z0))
            a_minor = reconstruction_history['a_minor'][-1]

            return R_axis, Z_axis, a_minor


        def _cal_psi_error(cov_u, H_u):
            return self.plasma.calc_psi_sigma(self.G_plasma_matrix, H_u, cov_u)

        def _cal_J_error(cov_u, H_u):
            return self.plasma.calc_J_sigma(H_u, cov_u)

        # endregion

        # --- record value of quantities
        self.delta_psi_record = reconstruction_history['delta_psi']
        self.residual_record = reconstruction_history['residual']
        self.total_iteration = len(reconstruction_history['delta_psi'])

        self.R_axis, self.Z_axis, self.a_minor = _cal_axis()

        self.plasma_pressure = self.plasma.calc_plasma_pressure()

        self.cal_beta_p()
        self.cal_li()
        self.cal_Lambda_virial()

        # --- record uncertainties of quantities
        try:
            cov_u = self.plasma.calc_coeff_cov(self.plasma.U)
            self.cov_u = cov_u
            H_u = self.plasma.calc_coeff_jacobian()
            self.sigma_psi = _cal_psi_error(cov_u, H_u)
            self.sigma_J = _cal_J_error(cov_u, H_u)
            self.sigma_pressure = self.plasma.calc_pressure_error(cov_u)

            self.beta_err = self.cal_beta_p_sigma(cov_u, self.plasma.calc_pressure_jacobian())
            self.li_err = self.cal_li_sigma(cov_u, H_u)

            # axis location error from the coefficient covariance (keeps psi correlations);
            # same plasma-flux response per unit coefficient as in cal_li_sigma
            nr, nz = self.grid.nr, self.grid.nz
            psi_basis = (self.grid.dr * self.grid.dz * self.G_plasma_matrix.reshape(nr * nz, nr * nz) @ H_u).reshape(nr, nz, -1)
            self.newton_solver.set_coefficient_model(psi_basis, cov_u)
            self.R_err, self.Z_err = self.newton_solver.location_error(self.sigma_psi)

            # virial Lambda (perturbs psi through newton_solver.update_psi and restores it)
            self.Lambda_virial_err = self.cal_Lambda_virial_sigma(cov_u, H_u)


            self.linAlgError = False

        except np.linalg.LinAlgError:
            print('LinAlgError unable to calculate error')
            self.sigma_psi = np.full((self.grid.nr, self.grid.nz), np.inf)
            self.sigma_J = self.sigma_psi.copy()
            self.sigma_pressure = self.sigma_psi.copy()
            self.cov_u = None
            self.R_err, self.Z_err = np.inf, np.inf
            self.beta_err, self.li_err = np.inf, np.inf
            self.Lambda_virial_err = np.inf

            self.linAlGError = True

        try:
            self.J_Rc_err, self.J_Zc_err = self.cal_J_centroid_sigma()
        except ValueError:
            self.J_Rc_err, self.J_Zc_err = np.inf, np.inf
        # --- record data at hcn channels ---
        self.density_profile = self.cal_n_e_profile()
        self.n_line = self.cal_n_e_line_average()
        self.n_line_SEM = self.cal_n_line_SEM()

        return

    def cal_line_integrated(self, profile: np.ndarray):
        'calculate lin integrated quantities from profile using line of sight of HCNS'

        line_values = profile[self.i_hcn, :]
        line_integrated = np.trapezoid(line_values, dx=self.grid.dz, axis=1)

        return line_integrated

    def cal_n_line_SEM(self):
        if self.cov_u is None:
            return np.full(len(self.i_hcn), np.inf)

        # Density at every grid point is a linear function of the same fitted
        # coefficients U (n = P(U)/T_e_profile, T_e_profile fixed), so points along
        # one line of sight are NOT independent -- they all move together as U
        # moves. Summing per-pixel variances (as if independent) ignores that
        # shared dependence. Instead, build the row d(n_line)/dU directly --
        # same construction as the pressure Jacobian, divided by T_e_profile and
        # summed along each chord -- and propagate cov_u through THAT, which
        # captures the full point-to-point covariance automatically.
        H_p = self.plasma.calc_pressure_jacobian().reshape(self.grid.nr, self.grid.nz, -1)
        H_p_los = H_p[self.i_hcn, :, :]                  # (n_channels, nz, num_basis)
        psi_n_los = self.psi_n[self.i_hcn, :]              # (n_channels, nz)

        H_n_los = np.divide(
            H_p_los, psi_n_los[..., np.newaxis],
            out=np.zeros_like(H_p_los),
            where=psi_n_los[..., np.newaxis] > 0
        )

        row = H_n_los.sum(axis=1)                          # d(sum_z n_z)/dU, per channel

        var_n_line = np.einsum('ki,ij,kj->k', row, self.cov_u, row)

        return np.abs(self.C * self.grid.dz / 2 / self.snapshot['Te_spitzer'] / self.hcn_chord_length) * np.sqrt(var_n_line)
    
    def cal_Te_profile(self, psi_n):
        # T(psi_n), peaking at the axis (psi_n = 1) and vanishing at the edge
        # (psi_n = 0), matching this codebase's psi_n convention.
        Te_spitzer = self.snapshot["Te_spitzer"]

        self.T_e_profile = np.where(self.plasma.inside_plasma, 2 * Te_spitzer * psi_n, 0.0)

        return self.T_e_profile

    def cal_n_e_profile(self):
        constant = self.C/(2*self.snapshot['Te_spitzer']*self.hcn_chord_length)
        n_e_profile = constant * np.divide(
            self.plasma_pressure, self.psi_n,
            out=np.zeros_like(self.grid.R),
            where=self.psi_n > 0
        )
        return n_e_profile
         
    def step_reconstruction(
        self,
        time,
        prev_R = 0.65,
        prev_Z = 0.00,
        save_GEQDSK=False,
    ):

        # perform equilibrium reconstruction
        reconstruction_history = self._reconstruction_pipeline(time, prev_R, prev_Z)

        # record quantities
        self._record_quantities(reconstruction_history)

        # save geqdsk
        if save_GEQDSK: self.save_geqdsk()
        
    ### GEQDSK export helpers ###
    def _trace_flux_surface(self, level):
        psi_spl = self.newton_solver.spl
        pts = trace_surface(psi_spl, level, self.R_axis, self.Z_axis, self.grid)

        mask = ~np.isnan(pts).any(axis=1)
        rbdry, zbdry = pts[mask,0], pts[mask,1]
        return rbdry, zbdry

    def _cal_fpol_element(self, psi_n):
        integral = self.plasma.calc_toroidal_integral(psi_n)

        g = np.sqrt(
            -2*self.plasma.delta_psi* 
            np.dot(self.plasma.U[self.plasma.num_pressure_basis:], integral) +
            self.plasma.calc_g_vac(self.snapshot["It"])**2
        )

        return g
    
    def save_geqdsk(self, save_name = None):
        psi_axis = self.newton_solver.spl.ev(self.R_axis, self.Z_axis)
        psi_edge = self.cal_psi_edge()

        # array of normalized psi to build 1D quantities
        psi_arr = np.linspace(psi_axis, psi_edge, self.grid.nr)
        psi_arr_n = self.plasma.calc_normalized_flux(psi_arr, psi_axis, psi_edge)

        # use R_in = 1 is equivalent to cancel them out
        pprime = sum(
            self.plasma.pressure_basis[i](R_in=1, psi_in=psi_arr_n)
            for i in range(self.plasma.num_pressure_basis)
        )

        ffprime = sum(
            self.plasma.toroidal_basis[i](R_in=1, psi_in=psi_arr_n) * self.plasma.mu0
            for i in range(self.plasma.num_toroidal_basis)
        )
            

        pres = np.array([self.plasma._calc_pressure_element(psi) for psi in psi_arr_n])
        fpol = np.array([self._cal_fpol_element(psi) for psi in psi_arr_n])

        qpsi = compute_q_profile(
            self.newton_solver.spl,
            psi_arr,
            fpol,
            self.R_axis,
            self.Z_axis,
            self.grid
        )

        rbdry, zbdry = self._trace_flux_surface(psi_edge)

        # Replace NaNs with 0.0 in all arrays written to the GEQDSK
        arrays = {
            "fpol": fpol,
            "pres": pres,
            "pprime": pprime,
            "ffprime": ffprime,
            "qpsi": qpsi,
            "psi": self.psi_total,
            "rbdry": rbdry,
            "zbdry": zbdry,
        }

        for name, arr in arrays.items():
            if np.isnan(arr).any():
                print(f"NaN value(s) found in '{name}'")
            arrays[name] = np.nan_to_num(arr, nan=0.0)

        fpol = arrays["fpol"]
        pres = arrays["pres"]
        pprime = arrays["pprime"]
        ffprime = arrays["ffprime"]
        qpsi = arrays["qpsi"]
        psi = arrays["psi"]
        rbdry = arrays["rbdry"]
        zbdry = arrays["zbdry"]

        gfile = geqdsk.GEQDSKFile(
            comment='T-FIT',                          # File/source label
            shot=self.tt1.shot,                       # Shot number
            nx=self.grid.nr,                          # R grid points
            ny=self.grid.nz,                          # Z grid points
            rdim=self.grid.r_max - self.grid.r_min,   # R domain width [m]
            zdim=self.grid.z_max - self.grid.z_min,   # Z domain height [m]
            rcentr=self.R_center_vessel,              # Reference R [m]
            rleft=self.grid.r_min,                    # Left R boundary [m]
            zmid=(self.grid.z_min + self.grid.z_max) / 2,  # Z domain midpoint [m]
            rmagx=self.R_axis,                        # Magnetic axis R [m]
            zmagx=self.Z_axis,                        # Magnetic axis Z [m]
            simagx=psi_axis,                         # Flux at magnetic axis         
            sibdry=psi_edge,                     # Flux at plasma boundary
            bcentr=self.plasma.calc_bcentr(self.snapshot["It"]),                            # Vacuum B_phi at rcentr
            cpasma=self.snapshot['Ip'][0],            # Plasma current [A]
            fpol=fpol,                                # F(psi) = R * B_phi
            pres=pres,                                # Pressure p(psi)
            ffprime=ffprime,                          # F * dF/dpsi
            pprime=pprime,                             # dp/dpsi
            psi=psi,                       # 2D psi(R,Z)
            qpsi=qpsi,                                 # Safety factor q(psi)
            nbdry=len(rbdry),                          # Number of boundary points
            nlim=len(self.lim_inner_surface_r),        # Number of limiter points
            rbdry=rbdry,                               # Boundary R coordinates
            zbdry=zbdry,                               # Boundary Z coordinates
            rlim=self.lim_inner_surface_r,             # Limiter R coordinates
            zlim=self.lim_inner_surface_z,             # Limiter Z coordinates
        )

        geqdsk_dir = os.path.join('results', 'shots', str(self.tt1.shot), 'geqdsk')
        os.makedirs(geqdsk_dir, exist_ok=True)

        name = f'GEQDSK_{self.tt1.shot}_{self._current_time:.5f}'
        if save_name is not None:
            name = save_name

        filename = os.path.join(
            geqdsk_dir,
            name
        )

        with open(filename, 'w') as fh:
            geqdsk.write(
                data=gfile,
                fh=fh,
                shot=self.tt1.shot,
                time=int(round(self._current_time * 1000)),
                )
        
        return

    ### Shafranov parameter ###
    def cal_beta_p(self):
        '''
        Calculate beta poloidal 
        βₚ = 4 / (μ₀ Iₚ² R₀) ∫ p dV,  R₀ = plasma.R_geo
        '''
        self.beta = self.plasma.calc_beta_poloidal(
            self.plasma_pressure,
            self.ip_reconstruct
        )

        return self.beta

    def cal_beta_p_sigma(self, cov_u, H_p):
        nr, nz = self.grid.nr, self.grid.nz

        g = np.array([
            self.plasma.calc_beta_poloidal(
                H_p[:,j].reshape(nr,nz), self.ip_reconstruct
                )
            for j in range(self.plasma.num_basis)
        ])

        return np.sqrt((max(g @ cov_u @ g, 0.0)))

    def cal_li_sigma(self, cov_u, H_u):
        nr, nz = self.grid.nr, self.grid.nz
        dA = self.grid.dr * self.grid.dz
        n_coeff = self.plasma.num_basis

        Ip = self.ip_reconstruct
        psi = self.psi_total
        psi_n = self.psi_n

        def li(psi_field):
            return self.plasma.calc_internal_inductance(psi_field, psi_n, Ip)

        # flux change per unit coefficient, shape (N, P)
        G = self.G_plasma_matrix.reshape(nr * nz, nr * nz)
        dpsi_dU = dA * G @ H_u

        # l_i is quadratic in psi, so a central difference gives the exact gradient dl_i/dU_j
        grad = np.empty(n_coeff)
        for j in range(n_coeff):
            d = dpsi_dU[:, j].reshape(nr, nz)
            grad[j] = 0.5 * (li(psi + d) - li(psi - d))

        return np.sqrt(max(grad @ cov_u @ grad, 0.0))
 
    def cal_li(self):
        '''
        Calculate internal inductance 
        lᵢ = 2 / (μ₀² Iₚ² R₀) ∫ |∇ψ|²/R² dV,  R₀ = plasma.R_geo
        '''

        self.li = self.plasma.calc_internal_inductance(
            self.psi_total, self.psi_n,
            self.ip_reconstruct
        )

        return self.li

    def cal_Lambda(self):
        '''
        Calculate Shafranov shift parameter
        Λ = βₚ + lᵢ/2
        '''
        if (not hasattr(self, 'beta')) or (not hasattr(self, 'li')):
            raise ValueError('EFIT is missing EFIT.beta or EFIT.li. Run reconstruction first!')

        self.Lambda = self.beta + self.li/2
        return self.Lambda

    ### Virial relationship ###
    # Lambda = beta_p + l_i/2 from the virial relations (Martynov & Pustovitov,
    # Phys. Plasmas 31, 082501 (2024), Eq. 36), using only the boundary poloidal
    # field, not the pressure/current profiles:
    #
    #     4 beta_p + 2 l_i = S1 + S2 (1 + R_T/R0)   ->   Lambda = [S1 + S2 (1 + R_T/R0)] / 4
    #
    #     S_k = 1/(Bpa^2 Omega) * closed-integral over S_pl of Bp^2 (q_k . n) dS
    #     q_1 = (R-R0) e_R + Z e_Z,  q_2 = R0 e_R,  q_3 = Z e_Z,  Bpa = mu0 Ip / L
    #
    # R_T needs p and B_t (not available from magnetics) -> R_T = R0 as in the paper.
    # NOTE: Lambda_virial is in the paper's normalisation (Bpa = mu0 Ip / L).

    def _virial_boundary(self, psi_edge=None):
        '''
        Traced LCFS (psi = psi_edge, default cal_psi_edge()) from the current
        self.newton_solver.spl and its per-segment geometry.
        Segment i runs from boundary point i to point i+1 (closed contour).

        returns R_mid, Z_mid, dl, n_R, n_Z, dZ, R_i, R_ip1 (one entry per segment)
          R_mid, Z_mid : segment midpoint (major radius, height)
          dl           : arc length of the segment (cubic Hermite fit)
          n_R, n_Z     : components of the outward unit normal
        '''
        level = self.cal_psi_edge() if psi_edge is None else psi_edge
        rb, zb = self._trace_flux_surface(level)
        # trace_surface casts 128 rays; too many missing rays gives a distorted polygon
        # if len(rb) < 115:
        #     raise RuntimeError('virial: LCFS trace failed (too few boundary points)')
        pts = np.column_stack((rb, zb))

        # trace_surface orders points by increasing angle about the axis, i.e.
        # counter-clockwise in (R, Z). Guard against a reversed ordering (signed area < 0).
        signed_area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        if signed_area < 0:
            pts = pts[::-1]

        nxt = np.roll(pts, -1, axis=0)
        chord = nxt - pts                     # (dR, dZ) of each segment
        ds = np.hypot(chord[:, 0], chord[:, 1])
        mid = 0.5 * (pts + nxt)
        dl = arc_length_segments(pts)

        # unit tangent t = chord/ds; outward normal of a counter-clockwise contour is
        # t rotated by -90 deg: (t_R, t_Z) -> (t_Z, -t_R)
        n_R = chord[:, 1] / ds
        n_Z = -chord[:, 0] / ds

        return mid[:, 0], mid[:, 1], dl, n_R, n_Z, chord[:, 1], pts[:, 0], nxt[:, 0]

    def _virial_plasma_volume(self):
        '''Omega = 2 pi sum_p R_p dA over the grid points inside the plasma.'''
        inside = self.plasma.inside_plasma
        return 2.0 * np.pi * np.sum(self.grid.R[inside]) * self.grid.dA

    def _virial_eval(self, psi_edge, ip, omega=None):
        '''
        S1, S2, S3 (paper Eq. 12) for the LCFS psi = psi_edge of the current
        self.newton_solver.spl and plasma current ip.
        omega : plasma volume; None -> volume of the boundary polygon pi * closed-int R^2 dZ
                (smooth in psi, needed for finite-difference derivatives; a grid mask
                is piecewise constant)

        returns S1, S2, S3, L (poloidal boundary length), omega
        '''
        spl = self.newton_solver.spl
        R_mid, Z_mid, dl, n_R, n_Z, dZ, R_i, R_ip1 = self._virial_boundary(psi_edge)
        R0 = self.plasma._get_R0()

        if omega is None:
            omega = np.pi * np.sum((R_i**2 + R_i * R_ip1 + R_ip1**2) / 3.0 * dZ)

        # poloidal field on the boundary, Bp = |grad psi| / R  (psi per radian)
        dpsi_dR = spl.ev(R_mid, Z_mid, dx=1, dy=0)
        dpsi_dZ = spl.ev(R_mid, Z_mid, dx=0, dy=1)
        Bp = np.hypot(dpsi_dR, dpsi_dZ) / R_mid

        # normalising field, Eq. 15: Bpa = mu0 Ip / L, L = poloidal length of the boundary
        L = np.sum(dl)
        Bpa = self.plasma.mu0 * abs(ip) / L

        # Area of the ring swept by each boundary segment when rotated about the torus
        # axis: circumference 2 pi R times width dl. Weight of each segment in the integral.
        dS = 2.0 * np.pi * R_mid * dl
        w = Bp**2 * dS / (Bpa**2 * omega)

        # q_k . n in components (both vectors lie in the R-Z plane)
        q1_n = (R_mid - R0) * n_R + Z_mid * n_Z    # q1 = (R - R0) e_R + Z e_Z
        q2_n = R0 * n_R                            # q2 = R0 e_R
        q3_n = Z_mid * n_Z                         # q3 = Z e_Z

        return np.sum(w * q1_n), np.sum(w * q2_n), np.sum(w * q3_n), L, omega

    def cal_shafranov_integrals(self):
        '''
        Shafranov integrals S1, S2, S3 (paper Eq. 12) for the current reconstruction,
        with the grid-sum plasma volume. Sets self.S1, self.S2, self.S3 and returns them.
        '''
        omega = self._virial_plasma_volume()
        self.S1, self.S2, self.S3, _, _ = self._virial_eval(
            self.cal_psi_edge(), self.ip_reconstruct, omega
        )

        return self.S1, self.S2, self.S3

    def cal_Lambda_virial(self, RT_over_R0=1.0):
        '''
        Lambda = beta_p + l_i/2 from Eq. 36 (paper normalisation).
        Sets self.Lambda_virial and returns it.
        '''
        try:
            S1, S2, _ = self.cal_shafranov_integrals()
        except RuntimeError:
            self.Lambda_virial = np.nan
            return self.Lambda_virial

        self.Lambda_virial = 0.25 * (S1 + S2 * (1.0 + RT_over_R0))

        return self.Lambda_virial

    def _virial_psi_edge(self, psi):
        '''psi_edge of an arbitrary total-flux field (same rule as cal_psi_edge, no side effects).'''
        psi_interp = interp.RegularGridInterpolator((self.grid.r_1d, self.grid.z_1d), psi)
        return np.min(psi_interp((self.lim_inner_surface_r, self.lim_inner_surface_z)))

    def cal_Lambda_virial_sigma(self, cov_u, H_u, RT_over_R0=1.0, rel_step=1e-3):
        '''
        1-sigma uncertainty of Lambda_virial from the coefficient covariance cov_u:

            sigma^2 = g^T cov_u g,    g_j = d Lambda_virial / d U_j

        Lambda_virial depends on U through psi (boundary location, Bp) and Ip = (A U)[-1].
        Lambda is NOT quadratic in psi (unlike l_i), so g_j is a central difference with a
        small step: psi -> psi +/- h_j * dpsi/dU_j, Ip -> Ip +/- h_j * dIp/dU_j, with h_j chosen
        so the largest flux change is rel_step * |psi_edge - psi_axis|.
        Sets self.Lambda_virial_err and returns it.
        Only the reconstruction uncertainty is propagated; the R_T = R0 approximation of
        Eq. 36 is a systematic error and is not included.
        '''
        nr, nz = self.grid.nr, self.grid.nz
        dA = self.grid.dr * self.grid.dz
        n_coeff = self.plasma.num_basis

        # flux and Ip change per unit coefficient (same chain as cal_li_sigma)
        G = self.G_plasma_matrix.reshape(nr * nz, nr * nz)
        dpsi_dU = dA * G @ H_u
        dip_dU = self.plasma.A[-1, :]

        inside = self.plasma.inside_plasma
        psi_scale = abs(self.psi_edge - self.psi_axis)

        def lam(psi, ip):
            self.newton_solver.update_psi(psi)      # rebuild the spline for the perturbed psi
            S1, S2, _, _, _ = self._virial_eval(self._virial_psi_edge(psi), ip)
            return 0.25 * (S1 + S2 * (1.0 + RT_over_R0))

        g = np.zeros(n_coeff)
        failed = False
        try:
            for j in range(n_coeff):
                d = dpsi_dU[:, j].reshape(nr, nz)
                d_max = np.max(np.abs(d[inside]))
                h_psi = rel_step * psi_scale / d_max if d_max > 0 else np.inf
                h_ip = rel_step * abs(self.ip_reconstruct) / abs(dip_dU[j]) if dip_dU[j] != 0 else np.inf
                h = min(h_psi, h_ip)
                if not np.isfinite(h):
                    continue    # coefficient does not enter psi or Ip

                plus = lam(self.psi_total + h * d, self.ip_reconstruct + h * dip_dU[j])
                minus = lam(self.psi_total - h * d, self.ip_reconstruct - h * dip_dU[j])
                g[j] = (plus - minus) / (2.0 * h)
        except RuntimeError:                                # boundary trace failed
            failed = True
        finally:
            self.newton_solver.update_psi(self.psi_total)   # always restore the solver state

        if failed:
            self.Lambda_virial_err = np.nan
            return self.Lambda_virial_err

        self.Lambda_virial_err = np.sqrt(max(g @ cov_u @ g, 0.0))

        return self.Lambda_virial_err


    ### External Constraint functions ###
    def add_snapshot(self, group_name:str, load_arr: list[np.ndarray]):
        '''
        add external diagnostic data to snapshot

        :param group_name: diagnostic group name
        :param load_arr: list of numpy arrays where list[i][:,0] = time in seconds and list[i][:,1] = value
        '''

        if group_name in self.snapshot:
            raise ValueError(f'Diagnostic {group_name} already exist in EFIT.snapshot')

        time_mat, data_mat = [], []
        for load in load_arr:

            ndim = np.ndim(load)
            if ndim != 2:
                raise ValueError(f'load_arr must be of dimension 3: dim(load_arr)={ndim+1}')

            time = load[:,0]
            value = load[:,1]

            time_mat.append(time)
            data_mat.append(value)

            if np.max(time > 1):
                warnings.warn(
                    '\033[91mmaximum time of new diagnsotic > 1s, Are you sure that the unit of time is in seconds?\033[0m'
                )
        self.snapshot = self.tt1._add_snapshot(group_name, time_mat, data_mat)
        
        return self.snapshot

    def add_diagnostic_constraint(
        self, name:str, load_arr: list[np.ndarray],
        weights: np.ndarray, exp_function: Callable, vac_function: Callable,
        response_constructor: Callable
    ):
        '''
        Add new diagnostic data as constraint in optimization

        :param name: name of diagnostic group
        :param load_arr: list of numpy arrays where list[i][:,0] = time in seconds and list[i][:,1] = value
        :param weights: array or list of weights to be used in optimization
        '''
        if len(weights) != len(load_arr):
            raise ValueError(
                f'''
                Unmatching shape of weights and number of diagnostics.
                {len(weights)=}, number of new diagnostics = {len(load_arr)}.
                '''
                )

        self.add_snapshot(name, load_arr)

        self.constraint._add_diagnostic(
            name, weights, exp_function,
            vac_function, response_constructor
        )

    ### Plotting functions ###
    def draw_contourf(self, value, contour_label='', ax=None, draw_LCFS = True): 

        if ax == None: _, ax = plt.subplots(1,1,figsize=(8,6))
    
        contourf = ax.contourf(
            self.grid.R,
            self.grid.Z,
            value,
            cmap="magma",
            levels=20
        )
    
        # -------------------------------------------------
        # Magnetic axis marker
        # -------------------------------------------------
    
        if draw_LCFS:
            ax.plot(self.R_axis, self.Z_axis, marker='x', color='white', markersize=12)
    
        # -------------------------------------------------
        # Limiters
        # -------------------------------------------------
    
        for i, lim in enumerate(self.tt1.wall.limiter):
            if len(lim.r) > 0 and len(lim.z) > 0:
                ax.plot(lim.r, lim.z, 'grey', linewidth=1, label=lim.name if i == 0 else "")
    
        # -------------------------------------------------
        # Vessel
        # -------------------------------------------------
    
        for i, ves in enumerate(self.tt1.wall.vessel):
            if len(ves.r) > 0 and len(ves.z) > 0:
                ax.plot(ves.r, ves.z, '-', color='grey', linewidth=2, label=ves.name if i == 0 else "")

        if draw_LCFS:
            # LCFS
            ax.contour(self.grid.R, self.grid.Z, self.psi_total, levels=[self.psi_edge], 
                    colors='white', linewidths=1, linestyles='--')
        
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    
        cbar = ax.figure.colorbar(
            contourf,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )
    
        cbar.set_label(contour_label, fontsize=8)
        cbar.ax.tick_params(labelsize=7)
    
        # Scientific notation with a single multiplier at the top
        formatter = ScalarFormatter(useMathText=False)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
    
        cbar.ax.yaxis.set_major_formatter(formatter)
    
        # Force plain "1e-3" instead of "×10⁻³"
        cbar.ax.yaxis.get_offset_text().set_fontsize(7)


        ax.set_xlim(self.grid.R[0, 0], self.grid.R[-1, 0])
        ax.set_ylim(self.grid.Z[0, 0], self.grid.Z[0, -1])
        return ax


if __name__ == "__main__":
    from core.weight import calc_sigma_preshot

    shot_num, run_num = 4398, 1003
    solver = EFIT(shot_num, run_num)
    solver.set_sigma(calc_sigma_preshot()[0])

    fig, ax = plt.subplots(1,1,figsize=(8,6))
    ax.contourf(solver.grid.R, solver.grid.Z, solver.psi_total)