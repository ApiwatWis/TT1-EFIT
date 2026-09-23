import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import os
import warnings
import pickle

import h5py
from scipy import interpolate as interp
from scipy.integrate import quad
from matplotlib.path import Path
from typing import Callable
from freeqdsk import geqdsk
from matplotlib.ticker import ScalarFormatter

from data_io.tt1_data_handling import TT1Machine
from core.green_matrix import GreenMatrixGenerator
from core.equilibrium_grid import EquilibriumGrid
from core.safety_factor import compute_q_profile, trace_surface
from reconstruction.plasma_model import PlasmaModel
from reconstruction.extremum_solver import NewtonExtremum

class EFIT:
    """
    Central class for equilibrium reconstruction that coordinates and integrates
    all subcomponents.

    The class's parameter <param> can be assigned directly with EFIT.<param> = <new_param>
    """
    # default parameters for initialization
    def default_plasma_current_density_profile(self, R, Z, R_center, Z_center, a_minor_guess=0.10):
        """
        Define the plasma density profile in `initialize_scaled_J` as simple parabolic
        """    
        r_dist = np.sqrt((R-R_center)**2 + (Z-Z_center)**2)

        # calculate current density
        if r_dist < a_minor_guess:
            return 1.0 - (r_dist / a_minor_guess)**2
        
        return 0.0

    def _extract_flux_loop_pos(self, flux_loop_indices: list[int] | slice):
        flux_loop_pos = [
            (loop.position[0].r, loop.position[0].z) 
            for loop in np.array(self.tt1.magnetics.flux_loop)[self.flux_loop_indices]
            ]
        
        return flux_loop_pos

    def _extract_bprobe_pos(self, probe_indices: list[int] | slice):
        bprobe_pos = []

        for idx in probe_indices:
            probe = self.tt1.magnetics.b_field_pol_probe[idx]
            theta_rad = probe.position.angle_pol
            bprobe_pos.append((probe.position.r, probe.position.z, theta_rad))
        
        return bprobe_pos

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

        # Machine parameters
        self.R_center_vessel: float = 0.65
        self.Z_center_vessel: float = 0.00

        # bounding mask for vacuum vessel
        # 0.20 is the minor radius mask (a_minor_mask)
        self._default_vessel_mask: np.ndarray = np.sqrt((self.grid.R - self.R_center_vessel)**2 + (self.grid.Z - self.Z_center_vessel)**2) <= 0.20
        self.vessel_mask: np.ndarray = self._default_vessel_mask


        ### instantiate required classes for calculation ###
        self.plasma = PlasmaModel(self.grid)
        self.gm = GreenMatrixGenerator()
        self.newton_solver = NewtonExtremum(
            psi=np.zeros((self.grid.nr, self.grid.nz)),
            grid=self.grid
        )

        ### EFIT parameters ###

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
            self.G_coils_matrix = self._cal_G_coils_matrix()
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

        # index of nearest R grid for HCN line of sight
        hcn_r = [h.position1.r for h in self.tt1.interferometer.hcns]
        self.i_hcn = [np.abs(self.grid.r_1d - r).argmin() for r in hcn_r]

        # --- fraction conversion for HCN validation ---

        # fraction assumption to convert Te to T
        self.Te_T = 1.374
        # fraction assumption to convert n to ne
        self.ne_n = 1.783

    def set_sigma(self,sigma, print_weights=False):
        (sigma_flux, sigma_tangent, sigma_normal, sigma_Ip) = sigma

        self.noise_flux = lambda exp_flux: sigma_flux
        self.noise_tangent = lambda exp_bprobe: sigma_tangent
        self.noise_normal = lambda exp_bprobe: sigma_normal
        self.noise_Ip = lambda exp_Ip: sigma_Ip

        self.weights = 1/np.concatenate(
            (self.noise_flux(0), self.noise_tangent(0), self.noise_normal(0), [self.noise_Ip(0)])
        )

        if print_weights:
            for diagnostic, weight in zip(self.diagnostic_names, self.weights):
                print(f"{diagnostic}: weight = {weight:.6e}")

    # BUG: this checking function is incomplete for other variables beside snapshot
    def _check_existance(self, param):
        """
        helper function to check existence of derived parameters before calculation
        :param param: name of parameter to check
        """

        if param is not None: return

        # dictionary linking parameters to function to execute
        name_function_dict: dict = {
            self.snapshot: self.load_snapshot.__name__,
            self.G_coils_matrix: self._cal_G_coils_matrix.__name__,
        }
        raise ValueError(
            f"Undefined parameters! Execute '{name_function_dict[param]}' first!"
        )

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
        new_flux_loop_indices=None, 
        new_probe_indices=None,
        new_current_density=None
        ):
        """
        Update all required parameters before Equilibrium reconstructions
        """

        if new_time is not None and self._current_time != new_time:
            self._current_time = new_time
            self.snapshot = self.load_snapshot(new_time)
            self.psi_coils = self.cal_vacuum_flux_on_grid()
            self.vac_loops = self._cal_vacuum_flux_at_loop()
            self.vac_tangent = self._cal_vac_b(projection='GBPT')
            self.vac_normal = self._cal_vac_b(projection='GBPN')

        # TODO: Remove
        if new_current_density is not None and new_current_density != self.default_plasma_current_density_profile:
            self.plasma_current_density_profile = new_current_density
            self.J_phi_scaled = self.initialize_scaled_J()
        
        if new_flux_loop_indices is not None and new_flux_loop_indices != self.flux_loop_indices:
            self.flux_loop_indices = new_flux_loop_indices
            self.flux_pos = self._extract_flux_loop_pos(self.flux_loop_indices)
            self.vac_loops = self._cal_vacuum_flux_at_loop()
            self.G_flux = self._cal_G_flux()
        
        if new_probe_indices is not None and new_probe_indices != self.probe_indices:
            self.probe_indices = new_probe_indices
            self.bprobe_pos = self._extract_bprobe_pos(self.probe_indices)
            self.G_bprobe = self._cal_G_bprobe()
            self.vac_tangent = self._cal_vac_b()

        return

    ### Flux loops ###
    def _cal_G_coils_matrix(self):
        """
        Green matrix to calculate the coils contribution to psi
        """
        #TODO: vectorization
        # --- Pre-compute PF Coils Green's Matrix ---
        num_pf_coils = len(self.tt1.pf_active.coil)
        self.G_coils_matrix = np.zeros((num_pf_coils, self.grid.nr, self.grid.nz))

        for pf_i, coil in enumerate(
                tqdm(self.tt1.pf_active.coil, desc="Precomputing PF Coils Response Matrix")
        ):
            turns = coil.turns
            for elem in coil.element:
                R_s = elem.r
                z_s = elem.z
                
                # Calculate the geometric response for this element across the whole grid
                for i in range(self.grid.nr):
                    for j in range(self.grid.nz):
                        R_d = self.grid.r_1d[i]
                        z_d = self.grid.z_1d[j]
                        
                        g_psi = self.gm.psi_green(R_s, z_s, R_d, z_d)
                        self.G_coils_matrix[pf_i, i, j] += g_psi * turns 
        
        print("PF Coils Response Matrix Precomputation Complete!")
        return self.G_coils_matrix


    def cal_vacuum_flux_on_grid(self):
        """
        Calculate contribution from the machine's coils to the poloidal flux (psi)
        """
        # Ensure that all required derived parameters exist
        self._check_existance(self.snapshot)
        if self.G_coils_matrix is None: self.G_coils_matrix = self._cal_G_coils_matrix()

        num_pf_coils = len(self.tt1.pf_active.coil)
        currents_array = np.array(self.snapshot['pf_currents'][:num_pf_coils])

        self.psi_coils = np.tensordot(currents_array, self.G_coils_matrix, axes=([0], [0]))
        
        return self.psi_coils

    def _cal_vacuum_flux_at_loop(self):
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
        # Ensure that all required derived parameters exist
        self._check_existance(self.snapshot)

        self.vac_loops = np.zeros(len(np.array(self.tt1.magnetics.flux_loop)[self.flux_loop_indices]))
        for k, (R_d, z_d) in enumerate(self.flux_pos):
            for pf_i, coil in enumerate(self.tt1.pf_active.coil):
                I_s = self.snapshot['pf_currents'][pf_i]
                turns = coil.turns
                for elem in coil.element:
                    self.vac_loops[k] += self.gm.psi_green(elem.r, elem.z, R_d, z_d) * I_s * turns * (2*np.pi)
        
        return self.vac_loops

    def _cal_G_flux(self):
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
        for k, (R_d, z_d) in enumerate(self.flux_pos):
            for i_grid in range(self.grid.nr):
                for j_grid in range(self.grid.nz):
                    self.G_flux[k, i_grid, j_grid] = self.gm.psi_green(self.grid.r_1d[i_grid], self.grid.z_1d[j_grid], R_d, z_d) * (2*np.pi)
            
        return self.G_flux

    ### Magnetic probes ###

    def _cal_vac_b(self, projection):
        """
        Calculate vacuum magnetic field at each magnetic probes
        """
        if projection.upper() == 'GBPT':
            projection_function = self.plasma._tangent_projection
            calibration_coeff = self._calibration_tangent

        elif projection.upper() == 'GBPN':
            projection_function = self.plasma._normal_projection
            calibration_coeff = self._calibration_normal

        else: raise ValueError('Unknown projection: Choose GBPT or GBPN')

        vac_signal = np.zeros(len(self.bprobe_pos))
        for k, (R_d, z_d, theta) in enumerate(self.bprobe_pos):
            for pf_i, coil in enumerate(self.tt1.pf_active.coil):
                I_s = self.snapshot['pf_currents'][pf_i]
                turns = coil.turns
                for elem in coil.element:
                    g_br, g_bz = self.gm.b_field_green(elem.r, elem.z, R_d, z_d)
                    b_proj = projection_function(g_br, g_bz, theta)
                    vac_signal[k] += b_proj * I_s * turns
        
        # add effects of toroidal field coil
        vac_signal += calibration_coeff[self.probe_indices] * self.snapshot["It"]

        return vac_signal
    
    def _cal_G_bprobe(self):
        """
        Calculate Green matrix of specified magnetic probes
        """
        self.G_bprobe = np.zeros((len(self.bprobe_pos), self.grid.nr, self.grid.nz,2))
        for k, (R_d, z_d, _) in enumerate(self.bprobe_pos):
            for i_grid in range(self.grid.nr):
                for j_grid in range(self.grid.nz):
                    g_br, g_bz = self.gm.b_field_green(self.grid.r_1d[i_grid], self.grid.z_1d[j_grid], R_d, z_d)
                    self.G_bprobe[k, i_grid, j_grid, :] = [g_br, g_bz]
        return self.G_bprobe

    ### Plasma density profile J ###
    def initialize_scaled_J(self, R_center, Z_center):
        """
        Initialize plasma current density profile on the computational grid using experimental data and defined profile_funciton
        """
        #TODO: vectorize function to omit nested looping necessity

        # create empty grid to store result
        J_phi_initial = np.zeros(shape = (self.grid.nr, self.grid.nz))

        # calculate current density profile at each grid
        for i in range(self.grid.nr):
            for j in range(self.grid.nz):
                R = self.grid.r_1d[i]
                Z = self.grid.z_1d[j]

                # assign current if inside plasma minor radius
                J_phi_initial[i,j] = self.plasma_current_density_profile(R=R, Z=Z, R_center=R_center, Z_center=Z_center)

        # scale current density according to measured plasma current from Rogowski coil
        measured_Ip = self.snapshot["Ip"][0]
        self.J_phi_scaled = self.plasma.scale_current_to_measured_Ip(J_phi_initial, self.grid.dr, self.grid.dz, measured_Ip)
        self.J_phi_scaled_init = self.J_phi_scaled
        return self.J_phi_scaled

    def vectorized_J(self, R_center, Z_center, a_minor, grid):
        # TODO: replace current initialize_scaled_J
        """
        Vectorized J calculation
        """
        J_phi = np.zeros(shape=(grid.nr, grid.nz))

        r_dist = np.sqrt((grid.R - R_center)**2 + (grid.Z - Z_center)**2)
        interior_mask = r_dist < a_minor

        J_phi[interior_mask] = 1.0 * (1.0-(r_dist[interior_mask] / a_minor)**2)
        return J_phi

    def _cal_loss(self):
        return np.sum((self.plasma.b_weighted - self.plasma.A_weighted @ self.plasma.U)**2)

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

    def cal_psi_edge(self):
        psi_interp = interp.RegularGridInterpolator((self.grid.r_1d, self.grid.z_1d), self.psi_total)
        psi_at_limiter = psi_interp((self.lim_inner_surface_r, self.lim_inner_surface_z))    
        self.psi_edge = np.min(psi_at_limiter)  
        return self.psi_edge

    def cal_J_centroid(self):
        """
        Calculate the centroid location of current density
        """

        ip = np.sum(self.J_phi_scaled)
        R_cen = np.sum(self.J_phi_scaled * self.grid.R) / ip
        Z_cen = np.sum(self.J_phi_scaled * self.grid.Z) / ip

        return R_cen, Z_cen

    def cal_J_centroid_sigma(self):
        J = self.J_phi_scaled
        sigma_J = self.sigma_J

        ip = np.sum(J)

        # Current centroids
        R_c = np.sum(J * self.grid.R) / ip
        Z_c = np.sum(J * self.grid.Z) / ip

        sigma_r = np.sqrt(np.sum(((self.grid.R - R_c) * sigma_J)**2)) / ip
        sigma_z = np.sqrt(np.sum(((self.grid.Z - Z_c) * sigma_J)**2)) / ip

        return sigma_r, sigma_z
    
    ### Main picard optimizer function ###
    def picard_optimization(self, prev_R, prev_Z,verbose = True, save_path = None):
        self._check_existance(self.snapshot)
        
        # --- prepare parameters ---
        if self.psi_coils is None: self.psi_coils = self.cal_vacuum_flux_on_grid()
        if self.vac_loops is None: self.vac_loops = self._cal_vacuum_flux_at_loop()
        if self.G_flux is None: self.G_flux = self._cal_G_flux()
        if self.G_bprobe is None: self.G_bprobe = self._cal_G_bprobe()
        if self.vac_tangent is None: self.vac_tangent = self._cal_vac_b(projection='GBPT')
        if self.vac_normal is None: self.vac_normal = self._cal_vac_b(projection='GBPN')

        if self.J_phi_scaled_init is None:
            self.J_phi_scaled_init = self.initialize_scaled_J(prev_R, prev_Z)

        # --- extract experimental data ---
        exp_flux = np.array(self.snapshot["flux_loops"])[self.flux_loop_indices]
        exp_tangent = np.array(self.snapshot["b_tangential"])[self.probe_indices]
        exp_normal = np.array(self.snapshot["b_normal"])[self.probe_indices]
        exp_Ip = self.snapshot["Ip"][0]

        # --- Picard Optimization ---

        # dictionary to store optmization history
        history_dict = {}
        def append_dict_helper(key, value):
            if key not in history_dict: history_dict[key] = [value]
            else: history_dict[key].append(value)
        
        psi_plasma = self.plasma.calc_plasma_flux(self.J_phi_scaled_init, self.G_plasma_matrix)

        # superposition the vacuum flux and plasma flux
        self.psi_i_plasma = psi_plasma
        self.psi_init_plasma = psi_plasma

        prev_delta_psi = np.inf
        for iteration in range(self.max_iterations):
            psi_total_n, psi_axis, psi_edge = self._normalize_flux()

            # Optimize plasma parameters (alpha, beta) to minimize the combined error
            # using weighted SVD

            params = self.plasma.optimize_parameters(
                psi_total_n, 
                # --- experimental values ---
                exp_Ip, exp_flux, exp_tangent, exp_normal,
                self.vac_loops, self.vac_tangent, self.vac_normal,
                # --- green matrices ---
                self.G_flux, self.G_bprobe,
                # --- noise values ----
                noise_flux=self.noise_flux(exp_flux), noise_tangent=self.noise_tangent(exp_tangent), 
                noise_normal=self.noise_normal(exp_normal), noise_Ip=self.noise_Ip(exp_Ip),
            )


            opt_alpha = [params[f'alpha{i+1}'] for i in range(self.plasma.num_pressure_basis)]
            opt_beta = [params[f'beta{i+1}'] for i in range(self.plasma.num_toroidal_basis)]

            # calculate residual
            res = self._cal_loss()

            J_phi_new = self.plasma.calc_current_density(
                self.grid.R, psi_total_n, params
            )

            psi_plasma_new = self.plasma.calc_plasma_flux(J_phi_new, self.G_plasma_matrix)
            psi_i_plasma_new = psi_plasma_new
            
            delta_psi_ = np.linalg.norm(psi_i_plasma_new - self.psi_i_plasma)

            if delta_psi_ > prev_delta_psi * 10:
                if verbose:
                    print(f"100x delta_psi increased ({prev_delta_psi:.4e} -> {delta_psi_:.4e}), stopping at iteration {iteration}")
                break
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
            'beta',
        ]

        signal_names = [
            *(f"flux_loops{i+1}" for i in range(5)),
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
        n_line_signal = np.empty((len(time_series), len(self.i_hcn)*2))

        # reconstruction time loop
        prev_R, prev_Z = 0.65, 0.0
        for i, t in enumerate(tqdm(time_series, desc=f'shot: {self.tt1.shot}')):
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

            plasma_disp[i] = [
                self.R_axis, self.Z_axis, self.a_minor, self.R_err, self.Z_err, 
                self.J_Rc, self.J_Zc, self.J_Rc_err, self.J_Zc_err,
                self.beta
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

        if save_hdf5:
            self.export_hdf5(filename=os.path.join('hdf5',f'{self.tt1.shot}.h5'))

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
            cov_psi = self.plasma.calc_psi_cov(
                self.G_plasma_matrix, H_u, cov_u
            )

            sigma_psi = np.sqrt(np.diag(cov_psi)).reshape(self.grid.nr, self.grid.nz)
            return sigma_psi

        def _cal_J_error(cov_u, H_u):
            cov_J = H_u @ cov_u @ H_u.T
            sigma_J = np.sqrt(np.diag(cov_J)).reshape(self.grid.nr, self.grid.nz)
            return sigma_J

        # endregion

        # --- record value of quantities
        self.delta_psi_record = reconstruction_history['delta_psi']
        self.residual_record = reconstruction_history['residual']
        self.total_iteration = len(reconstruction_history['delta_psi'])

        self.R_axis, self.Z_axis, self.a_minor = _cal_axis()

        self.plasma_pressure = self.plasma.calc_plasma_pressure()

        self.beta = self.plasma.calc_beta_poloidal(
            self.plasma_pressure,
            self.snapshot['Ip'][0], self.a_minor
            )

        # --- record uncertainties of quantities
        try:
            cov_u = self.plasma.calc_coeff_cov(self.plasma.U)
            self.cov_u = cov_u
            H_u = self.plasma.calc_coeff_jacobian()
            self.sigma_psi = _cal_psi_error(cov_u, H_u)
            self.sigma_J = _cal_J_error(cov_u, H_u)
            self.sigma_pressure = self.plasma.calc_pressure_error(cov_u)

            self.R_err, self.Z_err = self.newton_solver.location_error(self.sigma_psi)


            self.linAlgError = False

        except np.linalg.LinAlgError:
            print('LinAlgError unable to calculate error')
            self.sigma_psi = np.full((self.grid.nr, self.grid.nz), np.inf)
            self.sigma_J = self.sigma_psi.copy()
            self.sigma_pressure = self.sigma_psi.copy()
            self.cov_u = None
            self.R_err, self.Z_err = np.inf, np.inf

            self.linAlGError = True

        self.J_Rc_err, self.J_Zc_err = self.cal_J_centroid_sigma()

        # --- record data at hcn channels ---
        self.density_profile = self.cal_density_profile()
        self.n_line = self.cal_line_integrated(self.density_profile)
        self.n_line_SEM = self.cal_n_line_SEM()

        return

    def cal_line_integrated(self, profile: np.ndarray):
        'calculate lin integrated quantities from profile using line of sight of HCNS'

        line_values = profile[self.i_hcn, :]
        line_integrated = np.trapezoid(line_values, dx=self.grid.dz, axis=1)

        return line_integrated

    def cal_sigma_density(self): 
        #TODO: this can be added to _record_quantites but not yet necessary
        return np.divide(
            self.sigma_pressure, self.T_profile, 
            out=np.zeros_like(self.grid.R),
            where=(self.T_profile > 0)
            )

    def cal_n_line_SEM(self):
        #TODO: put 5 as len_los in hcn
        if self.cov_u is None:
            return np.full(len(self.i_hcn), np.inf)

        # Density at every grid point is a linear function of the same fitted
        # coefficients U (n = P(U)/T_profile, T_profile fixed), so points along
        # one line of sight are NOT independent -- they all move together as U
        # moves. Summing per-pixel variances (as if independent) ignores that
        # shared dependence. Instead, build the row d(n_line)/dU directly --
        # same construction as the pressure Jacobian, divided by T_profile and
        # summed along each chord -- and propagate cov_u through THAT, which
        # captures the full point-to-point covariance automatically.
        H_p = self.plasma.calc_pressure_jacobian().reshape(self.grid.nr, self.grid.nz, -1)
        H_p_los = H_p[self.i_hcn, :, :]                  # (n_channels, nz, num_basis)
        T_los = self.T_profile[self.i_hcn, :]              # (n_channels, nz)

        H_n_los = np.divide(
            H_p_los, T_los[..., np.newaxis],
            out=np.zeros_like(H_p_los),
            where=T_los[..., np.newaxis] > 0
        )

        row = H_n_los.sum(axis=1)                          # d(sum_z n_z)/dU, per channel

        var_n_line = np.einsum('ki,ij,kj->k', row, self.cov_u, row)

        return self.grid.dz / 5 * np.sqrt(var_n_line)
    
    def cal_T_profile(self, psi_n):
        # T(psi_n), peaking at the axis (psi_n = 1) and vanishing at the edge
        # (psi_n = 0), matching this codebase's psi_n convention.
        Te_spitzer = self.snapshot["Te_spitzer"]

        inside_plasma = (psi_n >= 0.0) & (psi_n <= 1.0)
        self.T_profile = np.where(inside_plasma, self.Te_T * 2 * Te_spitzer * psi_n, 0.0)

        return self.T_profile

    def cal_density_profile(self):
        T_profile = self.cal_T_profile(self.psi_n)
        n = np.divide(
            self.plasma_pressure, T_profile,
            out=np.zeros_like(self.plasma_pressure),
            where=T_profile > 0
        )
        return n * self.ne_n**-1           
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

    def _cal_bcentr(self): return self.plasma.mu0 /2/np.pi * self.snapshot["It"] / self.R_center_vessel * 40 * 16 # tf_turns * tf_coils_n TODO: add attribute directly to TT1Machine

    def _cal_fpol_element(self, psi_n):
        integral = np.array([
            quad(
                lambda psi: self.plasma.toroidal_basis[i](1, psi) * self.plasma.mu0,
                0, psi_n
            )[0] for i in range(self.plasma.num_toroidal_basis)
        ])

        g = np.sqrt(
            -2*self.plasma.delta_psi* 
            np.dot(self.plasma.U[self.plasma.num_pressure_basis:], integral) +
            (self._cal_bcentr() * self.R_center_vessel)**2
        )

        return g
    
    def save_geqdsk(self):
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
            bcentr=self._cal_bcentr(),                            # Vacuum B_phi at rcentr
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

        filename = os.path.join(
            'GEQDSK',
            f'GEQDSK_{self.tt1.shot}_{self._current_time:.5f}'
        )

        with open(filename, 'w') as fh:
            geqdsk.write(
                data=gfile,
                fh=fh,
                shot=self.tt1.shot,
                time=int(round(self._current_time * 1000)),
                )
        
        return

    ### Plotting functions ###
    def draw_contourf(self, value, contour_label='', ax=None): 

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