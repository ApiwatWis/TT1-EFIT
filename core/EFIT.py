import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import os
import warnings
import pickle

from scipy import interpolate as interp
from scipy.integrate import quad
from matplotlib.path import Path
from typing import Callable
from freeqdsk import geqdsk

from data_io.tt1_data_handling import TT1Machine
from core.green_matrix import GreenMatrixGenerator
from core.equilibrium_grid import EquilibriumGrid
from core.safety_factor import compute_q_profile
from reconstruction.plasma_model import PlasmaModel
from reconstruction.extremum_solver import NewtonExtremum

### Visualization tools ###
def plot_crossection(

    tt1: TT1Machine, grid: EquilibriumGrid,
    contour_value: np.ndarray, title: str = "", contour_label: str = ""
    ):
    """
    show plot of contour on the tt1 cross-section
    """
    fig, ax = plt.subplots(figsize=(6, 8))

    R_grid, Z_grid = np.meshgrid(grid.r_1d, grid.z_1d, indexing='ij')
    contour = ax.contourf(R_grid, Z_grid, contour_value, levels=50, cmap='plasma')

    tt1.plot_geometry(ax=ax, show_legend=False)

    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title(title)
    ax.grid()
    ax.set_aspect('equal', adjustable='box')
    plt.colorbar(contour, ax=ax, label=contour_label)
    plt.show()

### EFIT class ###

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
        self.plasma = PlasmaModel()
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

        self.noise_flux = lambda exp_flux: (
            np.ones_like(np.asarray(exp_flux))
            * 10**round(np.log10(np.max(np.abs(exp_flux))))
            if np.asarray(exp_flux).size
            else np.ones_like(np.asarray(exp_flux))
        )

        self.noise_tangent = lambda exp_tangent: (
            np.ones_like(np.asarray(exp_tangent))
            * 10**round(np.log10(np.max(np.abs(exp_tangent))))
            if np.asarray(exp_tangent).size
            else np.ones_like(np.asarray(exp_tangent))
        )

        self.noise_normal = lambda exp_tangent: (
            np.ones_like(np.asarray(exp_tangent))
            * 10**round(np.log10(np.max(np.abs(exp_tangent))))
            if np.asarray(exp_tangent).size
            else np.ones_like(np.asarray(exp_tangent))
        )

        self.noise_Ip = lambda exp_Ip: (
            10**round(np.log10(np.max(np.abs(exp_Ip))))
        )

        ### load discharg and derived parameters ###
        self.tt1.load_discharge()

        # limiters parameters
        self.lim_inner_surface_r, self.lim_inner_surface_z = self.tt1.get_inner_limiter_surface(R_center = self.R_center_vessel, Z_center=self.Z_center_vessel)

        # calculates or read existing green matrix
        self.G_plasma_matrix = self.plasma.get_plasma_response(self.grid, self.gm)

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

    def set_sigma(self,sigma):
        (sigma_flux, sigma_tangent, sigma_normal, sigma_Ip) = sigma

        self.noise_flux = lambda exp_flux: sigma_flux
        self.noise_tangent = lambda exp_bprobe: sigma_tangent
        self.noise_normal = lambda exp_bprobe: sigma_normal * np.inf
        self.noise_Ip = lambda exp_Ip: sigma_Ip * np.inf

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

    def _cal_loss(self, exp_flux, exp_tangent, exp_normal, exp_Ip, params):

        # read calculated signal
        num_flux = len(self.flux_loop_indices)
        num_bprobe = len(self.probe_indices)

        response_signal = self.plasma.A @ params

        cal_flux = response_signal[:num_flux]
        cal_tangent = response_signal[num_flux:num_bprobe+num_flux]
        cal_normal = response_signal[num_bprobe+num_flux: -1]
        cal_Ip = response_signal[-1]

        # calculate individual loss
        loss_flux = np.sum(
            ((exp_flux - self.vac_loops) - cal_flux)**2/self.noise_flux(exp_flux)**2
        )
        loss_tangent = np.sum(
            ((exp_tangent - self.vac_tangent) - cal_tangent)**2/self.noise_tangent(exp_tangent)**2
        )
        loss_normal = np.sum(
            ((exp_normal - self.vac_normal) - cal_normal)**2/self.noise_normal(exp_normal)**2
        )
        loss_Ip = (exp_Ip - cal_Ip)**2/self.noise_Ip(exp_Ip)**2

        return loss_flux + loss_tangent + loss_normal + loss_Ip

    def _normalize_flux(self):
        # Determine psi_axis and psi_edge for normalization
        # Determine geometry from the CURRENT total flux (plasma self-field + vacuum/coil field).
        # NOTE: vertical (and to a lesser extent radial) equilibrium position is set by the
        # coil field balancing the plasma current, not by the plasma's self-field alone, so
        # psi_axis/psi_edge/the plasma mask MUST be computed from the total field or the
        # reconstruction has no way to see displacement (especially in Z).
        psi_total = self.psi_i_plasma + self.psi_coils

        psi_total_masked = np.where(self.vessel_mask, psi_total, np.inf)
        psi_axis = np.min(psi_total_masked)

        # Determine psi_edge by interpolating the flux values at the inner limiter surface points
        psi_interp = interp.RegularGridInterpolator((self.grid.r_1d, self.grid.z_1d), psi_total)
        psi_at_limiter = psi_interp((self.lim_inner_surface_r, self.lim_inner_surface_z))
        psi_edge = np.min(psi_at_limiter)

        # Safeguard: If plasma vanishes entirely, force a tiny gradient so SVD doesn't crash
        if psi_axis >= psi_edge:   
            psi_axis = psi_edge - 1e-4

        # normalize using total flux
        return self.plasma.calc_normalized_flux(psi_total, psi_axis, psi_edge), psi_axis, psi_edge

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
        
        psi_plasma = self.plasma.calc_plasma_flux(self.grid, self.J_phi_scaled_init, self.G_plasma_matrix)

        # superposition the vacuum flux and plasma flux
        self.psi_i_plasma = psi_plasma
        self.psi_init_plasma = psi_plasma

        for iteration in range(self.max_iterations):
            psi_total_n, psi_axis, psi_edge = self._normalize_flux()

            # Optimize plasma parameters (alpha, beta) to minimize the combined error
            # using weighted SVD

            params = self.plasma.optimize_parameters(
                self.grid, psi_total_n, 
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
            res = self._cal_loss(exp_flux, exp_tangent, exp_normal, exp_Ip, np.array(opt_alpha + opt_beta))

            J_phi_new = self.plasma.calc_current_density(
                self.grid.R, psi_total_n, params
            )

            psi_plasma_new = self.plasma.calc_plasma_flux(self.grid, J_phi_new, self.G_plasma_matrix)
            psi_i_plasma_new = psi_plasma_new
            
            delta_psi_ = np.linalg.norm(psi_i_plasma_new - self.psi_i_plasma)
                
            # Update for next iteration
            self.psi_i_plasma = (self.mixing_fraction * psi_i_plasma_new) + ((1.0 - self.mixing_fraction) * self.psi_i_plasma)
            self.J_phi_scaled = J_phi_new

            # Extract macroscopic parameters for monitoring
            # (use total flux -- plasma self-field + coil field -- so the located axis
            # reflects the actual equilibrium position, not just where the current was seeded)
            macro_quant = self.plasma.get_macroscopic_parameters(
                self.grid, psi_i_plasma_new + self.psi_coils, psi_edge
            )

            # calculate change in norm of psi from last iteration    

            # store in history
            params = {
                "psi_axis": psi_axis,
                "R_center": macro_quant["R_axis"], "Z_center": macro_quant["Z_axis"],
                "a_minor": macro_quant["a_minor"],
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

        if delta_psi_ > self.tolerance:
            warnings.warn(f"Unable to acheive convergence at time: {self._current_time} s", RuntimeWarning)
        # add iterations to history dict
        history_dict["iteration"] = np.arange(0, iteration+1, 1)
        self.psi_total = self.psi_i_plasma + self.psi_coils

        # use final J as initial guess for future
        # self.J_phi_scaled_init = self.J_phi_scaled
        self.psi_n, *_ = self._normalize_flux()

        return history_dict
    
    def cal_psi_edge(self):
        self.psi_total = self.psi_i_plasma + self.psi_coils
        psi_interp = interp.RegularGridInterpolator((self.grid.r_1d, self.grid.z_1d), self.psi_total)
        psi_at_limiter = psi_interp((self.lim_inner_surface_r, self.lim_inner_surface_z))    
        self.psi_edge = np.max(psi_at_limiter)  
        return self.psi_edge        

    def series_reconstruction(self, time_step=2e-3, save_GEQDSK=False):
        # calculate discharge time and end
        self.t1, self.t2 = self.tt1.get_discharge_time()
        time_series = np.arange(self.t1,self.t2,time_step)

        # plasma displacement result
        disp_quantity = (
            'R_axis', 'Z_axis', 'a_minor',
            'R_err', 'Z_err',
            'beta',
        )

        signal_names = (
            *(f"flux_loops{i+1}" for i in range(5)),
            *(f"GBP{i+1}T" for i in range(12)),
            *(f"GBP{i+1}N" for i in range(12)),
            "Ip",
        )

        plasma_disp = np.empty((len(time_series), len(disp_quantity)))
        opt_signal = np.empty((len(time_series), len(signal_names)))
        plasma_signal = np.empty_like(opt_signal)

        for i, t in enumerate(tqdm(time_series)):

            # perform step reconstruction (initialize J at first step)
            self.step_reconstruction(
                time=t,
                initialize_J=(i == 0),
                save_GEQDSK=save_GEQDSK
            )

            # Record results

            plasma_disp[i] = [self.R_axis, self.Z_axis, self.a_minor, self.R_err, self.Z_err, self.beta]
            opt_signal[i] = self.plasma.A @ self.plasma.U
            plasma_signal[i] = self.plasma.b_vector

            # use result as initial guess for next time step
            self.J_phi_scaled_init = self.J_phi_scaled

        # convert signal to dict
        def cvt_dict_helper(keys, values):
            d = {name: signal for name, signal in zip(keys, values.T)}
            d['time'] = time_series
            return d

        self.plasma_disp = cvt_dict_helper(disp_quantity, plasma_disp)
        self.opt_signal = cvt_dict_helper(signal_names, opt_signal)
        self.plasma_signal = cvt_dict_helper(signal_names, plasma_signal)

        return

    def step_reconstruction(
        self,
        time,
        save_GEQDSK=False,
        n1_p=2,
        n1_g=1,
        n2_p=1,
        n2_g=1,
        lambda1_reg=1e-11,
        lambda2_reg=0.0,
        initialize_J=True
    ):
        # -------------------------------------------------
        # Update time
        # -------------------------------------------------

        self.update_params(
            new_time=time
        )

        # -------------------------------------------------
        # Initialize reconstruction
        # -------------------------------------------------
        if initialize_J:
            self._initialize_reconstruction()

        # -------------------------------------------------
        # First reconstruction stage
        # -------------------------------------------------

        first_hist = self._run_reconstruction_stage(
            n_p=n1_p,
            n_g=n1_g,
            lambda_reg=lambda1_reg,
        )

        # -------------------------------------------------
        # Warm-start second stage from first stage's result
        # -------------------------------------------------

        self.J_phi_scaled_init = self.J_phi_scaled

        # -------------------------------------------------
        # Second reconstruction stage
        # -------------------------------------------------

        second_hist = self._run_reconstruction_stage(
            n_p=n2_p,
            n_g=n2_g,
            lambda_reg=lambda2_reg,
        )

        # -------------------------------------------------
        # Record convergence information
        # -------------------------------------------------

        self._record_convergence_history(
            first_hist,
            second_hist,
        )

        # -------------------------------------------------
        # Find magnetic axis
        # -------------------------------------------------

        self._find_axis(
            second_hist
        )
        self.psi_edge = self.cal_psi_edge()
        # -------------------------------------------------
        # Calculate uncertainties (location, current, flux)
        # -------------------------------------------------

        self._calculate_uncertainties()


        # -------------------------------------------------
        # Calculate pressure
        # -------------------------------------------------

        self._calculate_pressure()
        self.sigma_pressure = self.plasma.calc_pressure_error(
            self.grid, self.cov_u
        )

        # Calculate beta
        self.beta = self.plasma.calc_beta_poloidal(
            self.plasma_pressure, self.grid, self.snapshot['Ip'][0], self.a_minor
        )

        # save GEQDSK
        if save_GEQDSK: self.save_geqdsk()
    def _initialize_reconstruction(self):

        self.J_phi_scaled_init = (
            self.initialize_scaled_J(
                self.R_center_vessel,
                self.Z_center_vessel,
            )
        )


    def _set_reconstruction_basis(
        self,
        n_p,
        n_g,
        lambda_reg,
    ):

        self.plasma.lambda_reg = lambda_reg

        pressure_basis = [
            lambda R_in, psi_in, i=i:
                R_in * psi_in**i
            for i in range(1, n_p + 1)
        ]

        toroidal_basis = [
            lambda R_in, psi_in, i=i:
                (
                    1.0
                    / (self.plasma.mu0 * R_in)
                ) * psi_in**i
            for i in range(1, n_g + 1)
        ]

        self.plasma.set_basis(
            pressure_basis=pressure_basis,
            toroidal_basis=toroidal_basis,
        )


    def _run_reconstruction_stage(
        self,
        n_p,
        n_g,
        lambda_reg,
    ):

        self._set_reconstruction_basis(
            n_p=n_p,
            n_g=n_g,
            lambda_reg=lambda_reg,
        )

        return self.picard_optimization(
            prev_R=self.R_center_vessel,
            prev_Z=self.Z_center_vessel,
            verbose=False,
        )


    def _record_convergence_history(
        self,
        first_hist,
        second_hist,
    ):

        first_delta_psi = first_hist["delta_psi"]
        first_residual = first_hist["residual"]

        second_delta_psi = second_hist["delta_psi"]
        second_residual = second_hist["residual"]

        self.delta_psi_record = (
            first_delta_psi
            + second_delta_psi
        )

        self.residual_record = (
            first_residual
            + second_residual
        )

        self.first_num_iteration = len(
            first_delta_psi
        )

        self.second_num_iteration = len(
            second_delta_psi
        )

        self.total_iteration = (
            self.first_num_iteration
            + self.second_num_iteration
        )


    def _find_axis(self, final_history):

        self.newton_solver.update_psi(
            self.psi_total
        )

        R0 = final_history["R_center"][-1]
        Z0 = final_history["Z_center"][-1]

        self.R_axis, self.Z_axis = (
            self.newton_solver.find_extremum(
                X0=(R0, Z0)
            )
        )

        self.a_minor = (
            final_history["a_minor"][-1]
        )


    def _calculate_pressure(self):

        self.plasma_pressure = np.abs(
            self.plasma.calc_plasma_pressure(
                self.grid
            )
        )


    def _calculate_uncertainties(self):
        """
        Propagate coefficient covariance (self.cov_u) through the
        coefficient Jacobian (H_u) into flux, current, and
        magnetic-axis location uncertainties.
        """

        try:

                self.cov_u = self.plasma.calc_coeff_cov(
                    self.plasma.U
                )

                H_u = self.plasma.calc_coeff_jacobian(
                    self.grid
                )

                # Flux uncertainty
                cov_psi = self.plasma.calc_psi_cov(
                    self.G_plasma_matrix,
                    self.grid,
                    H_u,
                    self.cov_u,
                )

                self.sigma_psi = (
                    np.sqrt(np.diag(cov_psi))
                    .reshape(
                        self.grid.nr,
                        self.grid.nz,
                    )
                )

                # Current uncertainty
                cov_J = H_u @ self.cov_u @ H_u.T

                self.sigma_J = (
                    np.sqrt(np.diag(cov_J))
                    .reshape(
                        self.grid.nr,
                        self.grid.nz,
                    )
                )

                # Axis location uncertainty
                self.R_err, self.Z_err = (
                    self.newton_solver.location_error(
                        self.sigma_psi
                    )
                )

                self.linAlgError = False

        except np.linalg.LinAlgError:

                self.linAlgError = True

                self.sigma_psi = np.zeros(
                    (
                        self.grid.nr,
                        self.grid.nz,
                    )
                )

                self.sigma_J = np.zeros(
                    (
                        self.grid.nr,
                        self.grid.nz,
                    )
                )

                self.R_err = 0
                self.Z_err = 0

    ### GEQDSK export helpers ###
    def _trace_flux_surface(self, level):
        """
        Trace the closed contour of self.psi_total at the given flux `level`
        and return the (R, Z) points of the segment enclosing the magnetic
        axis -- i.e. the last closed flux surface, used for rbdry/zbdry.
        """
        fig, ax = plt.subplots()
        cs = ax.contour(self.grid.R, self.grid.Z, self.psi_total, levels=[level])
        plt.close(fig)

        if hasattr(cs, "allsegs"):
            segments = cs.allsegs[0] if cs.allsegs else []
        else:
            segments = [
                poly
                for path in cs.get_paths()
                for poly in path.to_polygons()
            ]

        if not segments:
            warnings.warn(
                "No closed contour found at the requested flux level; "
                "GEQDSK boundary (rbdry/zbdry) will be empty.",
                RuntimeWarning,
            )
            return np.array([]), np.array([])

        axis_pt = (self.R_axis, self.Z_axis)
        enclosing = [seg for seg in segments if Path(seg).contains_point(axis_pt)]
        boundary = enclosing[0] if enclosing else max(segments, key=len)

        return boundary[:, 0], boundary[:, 1]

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
        # TODO: fix psi_edge all nans should be gone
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
            psi=self.psi_total,                       # 2D psi(R,Z)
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


if __name__ == "__main__":
    # quick tests

    tt1 = TT1Machine(shot = 1641, run = 1003)
    flux_loop_indices = slice(None,5)

    probe_indices = [0,3,6,9]

    self = EFIT(tt1)
    self.tolerance = 1e-4

    # --- time 1 ---
    snapshot = self.load_snapshot(time = 340/1000)

    history = self.picard_optimization(prev_R=self.R_center_vessel, prev_Z=self.Z_center_vessel)
    
    # Assuming your TT1Machine instance is named `tt1`
    psi_edge = self.cal_psi_edge()

    self.plasma.plot_flux_map(
        grid=self.grid, 
        psi_total=self.psi_total, 
        psi_edge=psi_edge, 
        machine=tt1,               # Pass the TT-1 machine data
        added_text=f'psi_total at t = {340:.2f} ms',
        show_grid=True,
        show_legend=False
    )

    # --- time 2 ---
    self.update_params(new_time = 380/1000, new_flux_loop_indices=[0,1,4,5,6])
    history = self.picard_optimization(prev_R=self.R_center_vessel, prev_Z=self.Z_center_vessel)
    psi_edge = self.cal_psi_edge()

    self.plasma.plot_flux_map(
        grid=self.grid, 
        psi_total=self.psi_total, 
        psi_edge=psi_edge, 
        machine=tt1,               # Pass the TT-1 machine data
        added_text=f'psi_total at t = {380:.2f} ms',
        show_grid=True,
        show_legend=False
    )

    def plot_helper(history: dict, key: str, ax=None):

        if ax is None:
            fig, ax = plt.subplots(1, figsize=(8, 6))

        ax.plot(history["iteration"], history[key], ".-")
        ax.set_xlabel("iteration")
        ax.set_ylabel(key)

        return ax

    fig, ax = plt.subplots(nrows=5, ncols=1, sharex=True, figsize=(12,10))

    plot_helper(history, "R_center", ax=ax[0])
    plot_helper(history, "Z_center", ax=ax[1])
    plot_helper(history, "a_minor", ax=ax[2])
    plot_helper(history, "delta_psi", ax=ax[4])
    plot_helper(history, "residual", ax=ax[3])


    fig.suptitle(f"Optimization at t = {self._current_time * 1000:.2f} ms")
    plt.tight_layout()
    plt.show()

    print(history)