import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

class PlasmaModel:
    """
    Handles the physics of the plasma current density for Grad-Shafranov.
    """
    def __init__(self, grid, mu0=4*np.pi*1e-7, R_center_vessel=0.65, tf_turns=40, tf_coils_n=16):
        self.mu0 = mu0
        self.grid = grid
        # --- toroidal-field machine parameters (used for the vacuum g = R*B_phi) ---
        self.R_center_vessel = R_center_vessel
        self.tf_turns = tf_turns        # turns per TF coil
        self.tf_coils_n = tf_coils_n    # number of TF coils
        self.eV_J = 1.60218e-19

        # --- Define basis functions ---
        # Pressure basis functions (yj) should be written as:
        #     R_in * yj
        #
        # Toroidal field basis functions (yj) should be written as:
        #     1 / (mu0 * R_in) * yj
        #
        # These forms include the scaling factors required by the
        # analytical solution.

        
        self.set_basis(

            pressure_basis=[
                lambda R_in, psi_in, i=i: R_in * psi_in**i
                for i in range(1, 4 + 1) # 4th order pressure
            ],

            toroidal_basis=[
                lambda R_in, psi_in, i=i: (1.0 / (self.mu0 * R_in)) * psi_in**i
                for i in range(1, 1 + 1) # 1st order filed function
                ]
        )
        # --- Regularization parameters ---
        self.L = np.diag(np.ones(self.num_basis)) # regularization matrix (high diagonal -> high penelization)
        self.lambda_reg = 1e-11

        # location of magnetic probes used for projection
        self.bprobe_pos = None
        # --- debugging attributes ---
        self.A = None
        self.b_vector = None

        self.A_weighted = None
        self.b_weighted = None

        self.vac_flux = None
        self.vac_tangent = None

        self.vac_tangent = None
        self.vac_normal = None


    def set_basis(self, pressure_basis: list, toroidal_basis: list) -> None:
        """
        setup new basis for preesure and toroidal field functions. Also update total basis and respective numbers
        """
        self.pressure_basis, self.toroidal_basis = pressure_basis, toroidal_basis
        self.num_pressure_basis, self.num_toroidal_basis = len(self.pressure_basis), len(self.toroidal_basis)

        self.all_basis = self.pressure_basis + self.toroidal_basis 
        self.num_basis = self.num_pressure_basis + self.num_toroidal_basis

        self.L = np.diag(np.ones(self.num_basis))
        
        return

    def calc_normalized_flux(self, psi_total: np.ndarray, psi_axis: float, psi_edge: float) -> np.ndarray:
        """
        Converts the raw flux grid into normalized flux psi_N [0, 1].
        """
        # Avoid division by zero if the plasma hasn't formed yet
        if np.isclose(psi_edge, psi_axis):
            return np.ones_like(psi_total) * 2.0  # Treat everything as vacuum

        psi_n = (psi_edge - psi_total) / (psi_edge - psi_axis)
        self.psi_n = psi_n
        self.delta_psi = psi_edge - psi_axis
        return psi_n

    def scale_current_to_measured_Ip(self, J_phi: np.ndarray, dR: float, dZ: float, measured_Ip: float):
        """
        Scales the calculated J_phi so that its spatial integral exactly matches
        the measured total plasma current (I_p) from the TT-1 Rogowski coils.
        """
        # Integrate J_phi over the grid area to get total simulated current
        simulated_Ip = np.sum(J_phi) * dR * dZ
        
        if np.isclose(simulated_Ip, 0.0):
            return J_phi # Prevent division by zero if plasma is empty
            
        # Create a scaling factor
        scaling_factor = measured_Ip / simulated_Ip
        self.scaling_factor = scaling_factor

        # Scale the entire 2D current profile
        return J_phi * scaling_factor
    
    def get_plasma_response(self, gm):
        """
        Loads the precomputed Green's matrix from disk, or calculates and saves it
        if the file does not exist yet.
        """
        grid = self.grid

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filename = os.path.join(
            repo_root, 'core', 'computed_green', 'G_plasma_response',
            f"tt1_plasma_response_{grid.nr}x{grid.nz}.npy"
            )

        if os.path.exists(filename):
            print(f"Loading precomputed Response Matrix from {filename}... ", end="")
            G_matrix = np.load(filename)
            print("Done!")
            
            # Optional Safety Check: Ensure the loaded matrix matches current grid
            expected_shape = (grid.nr, grid.nz, grid.nr, grid.nz)
            if G_matrix.shape != expected_shape:
                raise ValueError(f"Loaded matrix shape {G_matrix.shape} does not match grid {expected_shape}. Delete the file and re-run.")
                
            return G_matrix
            
        else:
            print(f"File {filename} not found. Calculating from scratch...")
            r = np.asarray(grid.r_1d, dtype=float)
            z = np.asarray(grid.z_1d, dtype=float)

            # one broadcast call over (source r, source z, detector r, detector z)
            t0 = time.perf_counter()
            print("Calculating G_matrix...", end=" ", flush=True)
            G_matrix = gm.psi_green(
                r[:, None, None, None], z[None, :, None, None],    # source (i_s, j_s)
                r[None, None, :, None], z[None, None, None, :],    # detector (i_d, j_d)
            )                                                      # -> (nr, nz, nr, nz)
            print(f"done in {time.perf_counter() - t0:.1f} s")

            print(f"Saving matrix to {filename}...")
            np.save(filename, G_matrix)
            return G_matrix
        
    def calc_plasma_flux(self, J_phi: np.ndarray, G_matrix: np.ndarray) -> np.ndarray:
        """
        Calculates the plasma flux instantly using matrix multiplication.
        """
        # Current (Amperes) in each pixel = J_phi * area
        I_grid = J_phi * (self.grid.dr * self.grid.dz)
        
        # Matrix multiplication over the source axes (0 and 1)
        # This collapses the 4D matrix against the 2D current grid, leaving a 2D flux grid
        psi_plasma = np.tensordot(I_grid, G_matrix, axes=([0,1], [0,1]))
        
        return psi_plasma   

    def calc_current_density(self, R_grid: np.ndarray, psi_n: np.ndarray, popt: np.ndarray[float]) -> np.ndarray:
        """
        Calculates J_phi using a 2nd-order zero-edge polynomial profile basis.
        
        :param R_grid: 2D array of R coordinates
        :param psi_n: 2D array of normalized poloidal flux
        :param alpha1, alpha2: 1st and 2nd order pressure gradient coefficients
        :param beta1, beta2: 1st and 2nd order poloidal current function coefficients
        :return: 2D array of toroidal current density J_phi
        """
        
        # Create a mask so current is strictly zero outside the plasma
        inside_plasma = (psi_n >= 0.0) & (psi_n <= 1.0)
        
        # Initialize an array of zeros
        J_phi = np.zeros_like(R_grid)
        
        # Extract only the coordinates inside the plasma
        R_in = R_grid[inside_plasma]
        psi_n_in = psi_n[inside_plasma]
        
        # --- calculate J_phi ---

        computed_pressure_basis = np.array([basis(R_in, psi_n_in) for basis in self.pressure_basis])
        computed_toroidal_basis = np.array([basis(R_in, psi_n_in) for basis in self.toroidal_basis])

        # effect from pressure function (R factor already in basis)
        pressure_effect = np.tensordot(self.U[:self.num_pressure_basis], computed_pressure_basis, axes=(0,0))
        # effect from toroidal field function (1/(mu0*R)) factor alread in basis
        toroidal_effect = np.tensordot(self.U[self.num_pressure_basis:], computed_toroidal_basis, axes=(0,0))

        J_phi[inside_plasma] = pressure_effect + toroidal_effect
        
        return J_phi

    def _calc_pressure_element(self, psi_n):
        integral = np.array([
            quad(
                lambda psi: self.pressure_basis[i](1, psi),
                0, psi_n
            )[0]
            for i in range(self.num_pressure_basis)
        ])
        return np.abs(-self.delta_psi * np.dot(self.U[:self.num_pressure_basis], integral)) / self.eV_J

    def calc_plasma_pressure(self) -> np.ndarray:
        pressure = np.zeros_like(self.psi_n)

        inside_plasma = (self.psi_n >= 0.0) & (self.psi_n <= 1.0)

        for idx, psi_n in np.ndenumerate(self.psi_n):
            if not inside_plasma[idx]:
                continue

            pressure[idx] =  self._calc_pressure_element(psi_n)

        return pressure

    def calc_pressure_jacobian(self):
        """
        Construct the Jacobian H_p = dP/dU for the plasma pressure.

        Only the pressure-basis coefficients (alpha_i) affect pressure —
        the toroidal-field coefficients (beta_i) have zero effect — so
        those columns are left as zero, matching the column layout used
        by calc_coeff_jacobian.

        Returns
        -------
        H_p : ndarray
            Shape = (Ngrid, Ncoeff)

            Rows    : plasma grid points (flattened, same order as
                    self.psi_n.ravel() / reshape(grid.nr, grid.nz))
            Columns : fitted coefficients
                    [alpha1 ... alphaNp beta1 ... betaNt]
        """

        inside_plasma = (self.psi_n >= 0.0) & (self.psi_n <= 1.0)

        H_p = np.zeros((self.psi_n.size, self.num_basis))

        for idx, psi_n_val in np.ndenumerate(self.psi_n):

            if not inside_plasma[idx]:
                continue

            integral = np.array([
                quad(
                    lambda psi: self.pressure_basis[i](1, psi),
                    0, psi_n_val
                )[0]
                for i in range(self.num_pressure_basis)
            ])

            flat_idx = np.ravel_multi_index(idx, self.psi_n.shape)

            H_p[flat_idx, :self.num_pressure_basis] = -self.delta_psi * integral

        return H_p / self.eV_J


    def calc_pressure_error(self, cov_u):
        """
        Propagate coefficient covariance (cov_u) through the pressure
        Jacobian (H_p) into a pressure uncertainty map, mirroring how
        sigma_J is derived from H_u.

        Parameters
        ----------
        cov_u : (P, P)
            Covariance of fitted coefficients, e.g. from calc_coeff_cov.

        Returns
        -------
        sigma_pressure : ndarray, shape (grid.nr, grid.nz)
            1-sigma uncertainty on the pressure profile.
        """

        H_p = self.calc_pressure_jacobian()

        cov_pressure = H_p @ cov_u @ H_p.T

        sigma_pressure = np.sqrt(np.diag(cov_pressure)).reshape(
            self.grid.nr, self.grid.nz
        )

        return sigma_pressure

    def calc_beta_poloidal(self, pressure_mesh, Ip, a_minor):
        a_minor += 1e-10 ## safeguard zero division
        dA = self.grid.dr * self.grid.dz

        weights = self.grid.R * dA

        P_avg = np.sum(pressure_mesh * weights) / np.sum(weights)

        B_theta = self.mu0 * Ip / (2.0 * np.pi * a_minor)

        beta_poloidal = 2.0 * self.mu0 * P_avg / B_theta**2

        return beta_poloidal * self.eV_J

    #TODO: keep inside_plasma as attribute => prevent psi_n argument
    def calc_internal_inductance(self, psi, psi_n, Ip, R0):
        '''
        In axisymmetric along toroidal direction, internal inductance
        
        l_i = (4π / (R₀ μ₀² Iₚ²)) ∫_P |∇ψ|² dA        
        '''
        constant = (4 * np.pi ) / (R0 * self.mu0**2 * Ip**2)

        dA = self.grid.dr * self.grid.dz

        dpsi_dR, dpsi_dZ = np.gradient(psi, self.grid.r_1d, self.grid.z_1d)
        grad_psi2 = dpsi_dR**2 + dpsi_dZ**2

        inside_plasma = (psi_n >= 0.0) & (psi_n <= 1.0)
        integral = np.sum(grad_psi2[inside_plasma]) * dA

        return constant * integral

    def _setup_weights(self, 
            flux_measured, tangent_measured, normal_measured, 
            noise_flux, noise_tangent, noise_normal, noise_Ip
            ):
        """
        Helper functions to setup total weights in parameters optimizaiton
        """
        # 1. Setup Weights (1 / sigma)

        assert noise_flux.shape == flux_measured.shape, 'Unmatching shape between noise flux and flux_measured'
        assert noise_tangent.shape == tangent_measured.shape, 'Unmatching shape between noise _bprobe and tangent_measured'
        assert noise_normal.shape == normal_measured.shape, 'Unmatching shape between noise _bprobe and tangent_measured'
        assert isinstance(noise_Ip, float) or isinstance(noise_Ip, int), 'Ip must be float'

        w_flux = np.ones(len(flux_measured)) / noise_flux
        w_tangent = np.ones(len(tangent_measured)) / noise_tangent
        w_normal = np.ones(len(normal_measured)) / noise_normal
        w_Ip = np.array([1.0 / noise_Ip])
        w_total = np.concatenate([w_flux, w_tangent, w_normal, w_Ip])
        
        return w_total

    def _setup_basis_functions(self, psi_n):

        inside_plasma = (psi_n >= 0.0) & (psi_n <= 1.0)
          
        R_in = self.grid.R[inside_plasma]
        psi_in = psi_n[inside_plasma]

        B = [
            np.zeros_like(self.grid.R) for _ in range(self.num_basis)
            ]

        for i in range(self.num_basis): 
            B[i][inside_plasma] = self.all_basis[i](R_in, psi_in)

        return B
    
    def _tangent_projection(self, g_br, g_bz, theta):
        return (g_br * np.cos(theta)) - (g_bz * np.sin(theta))

    def _normal_projection(self, g_br, g_bz, theta):
        return ((-g_br * np.sin(theta)) - (g_bz * np.cos(theta)))*-1

    def _build_A(self,
                w_total,
                flux_measured, tangent_measured, 
                G_flux, G_bprobe, 
                dA, bases
        ):
        
        def _projection_helper(probe_index, projection_function):
            theta = self.bprobe_pos[probe_index][-1]
            A_matrix[row_idx, j] = np.sum(
                projection_function(
                    G_bprobe[probe_index][...,0], #g_br
                    G_bprobe[probe_index][...,1], #g_bz
                    theta)
                * basis * dA
            )

            return

        A_matrix = np.zeros((len(w_total), self.num_basis))
        
        for j, basis in enumerate(bases):
            row_idx = 0
            # Flux loop responses
            for i in range(len(flux_measured)):
                A_matrix[row_idx, j] = np.sum(G_flux[i] * basis * dA)
                row_idx += 1
            # B-probe responses
            for i in range(len(tangent_measured)):
                _projection_helper(i, self._tangent_projection)
                row_idx += 1

            for i in range(len(tangent_measured)):
                _projection_helper(i, self._normal_projection)
                row_idx += 1
            # Total plasma current constraint
            A_matrix[row_idx, j] = np.sum(basis * dA)
        
        return A_matrix

    def _subtract_vacuum_signal(self, 
            flux_measured, tangent_measured, normal_measured, exp_Ip,
            vac_flux, vac_tangent, vac_normal
            ):

        # BUG: should -1 be multiplied to everything?
        b_flux = -1 * np.array(flux_measured) - np.array(vac_flux) # psi = -poloidal_flux / 2pi
        b_tangent = np.array(tangent_measured) - np.array(vac_tangent)
        b_normal = np.array(normal_measured) - np.array(vac_normal)
        b_Ip = np.array([exp_Ip])

        # NOTE: TT1 installation error => sign flip
        b_tangent[[-2,-1]] *= -1
        b_normal[[-2,-1]] *= -1

        b_vector = np.concatenate([b_flux, b_tangent, b_normal, b_Ip])

        self.vac_flux, self.vac_tangent, self.vac_normal = vac_flux, vac_tangent, vac_normal

        return b_vector

    def calc_bcentr(self, It):
        """
        Vacuum toroidal field at R_center_vessel from the TF coil current It
        (moved here from EFIT._cal_bcentr).
        """
        return self.mu0 / 2 / np.pi * It / self.R_center_vessel * self.tf_turns * self.tf_coils_n

    def calc_g_vac(self, It):
        """
        Vacuum g = R * B_phi, the value of g at psi_n = 0 (edge). Independent of psi.
        """
        return self.calc_bcentr(It) * self.R_center_vessel

    def calc_toroidal_integral(self, psi_n):
        """
        Integral of the toroidal basis functions, int_0^psi_n mu0 * phi_i(R=1, psi) dpsi,
        one entry per toroidal basis function. Shared by the fpol calculation (EFIT) and the
        g constraint rows, so the two cannot drift apart:
            g^2(psi_n) = g_vac^2 - 2 * delta_psi * sum_i beta_i * integral_i
        """
        return np.array([
            quad(
                lambda psi: self.toroidal_basis[i](1, psi) * self.mu0,
                0, psi_n
            )[0] for i in range(self.num_toroidal_basis)
        ])

    def _build_g_rows(self, psi_n, r_idx, g, sigma_g, It):
        """
        Weighted least-squares rows for a weak constraint on g at midplane points
        (r_idx, nz//2). g^2 is affine in beta (alpha columns are zero):
            g^2 - g_vac^2 = -2 * delta_psi * sum_i beta_i * int_0^psi_n mu0 * phi_i dpsi
        Each row and target is divided by sigma_{g^2} = 2 * g * sigma_g.
        Points outside the plasma (psi_n <= 0 or > 1) carry no information and are dropped.
        """
        r_idx = np.atleast_1d(r_idx)
        g = np.atleast_1d(g).astype(float)
        if r_idx.shape != g.shape:
            raise ValueError("g_constraint: 'r_idx' and 'g' must have the same shape")
        sigma_g = np.broadcast_to(np.asarray(sigma_g, dtype=float), g.shape)

        psi_pts = psi_n[r_idx, self.grid.nz // 2]
        inside = (psi_pts > 0.0) & (psi_pts <= 1.0)
        psi_pts, g, sigma_g = psi_pts[inside], g[inside], sigma_g[inside]

        A_g = np.zeros((len(psi_pts), self.num_basis))
        for k, psi_k in enumerate(psi_pts):
            A_g[k, self.num_pressure_basis:] = -2 * self.delta_psi * self.calc_toroidal_integral(psi_k)

        d = g**2 - self.calc_g_vac(It)**2
        sigma_g2 = 2 * g * sigma_g

        return A_g / sigma_g2[:, None], d / sigma_g2

    def optimize_parameters(self, 
        psi_n, exp_Ip, 
        flux_measured, tangent_measured, normal_measured,
        vac_flux, vac_tangent, vac_normal,
        G_flux, G_bprobe, 
        noise_flux=1.0, noise_tangent=1.0, noise_normal=1.0, noise_Ip=1.0, 
        g_constraint=None,
        ):
        """
        Optimizes the free profile parameters using weighted least-squares with
        optional Tikhonov (ridge) regularization.

        :param psi_n: 2D array of the current iteration's normalized flux
        :param exp_Ip: Total measured plasma current [Amperes]
        :param flux_measured: List/Array of experimental flux loop measurements
        :param tangent_measured: List/Array of experimental B-probe measurements
        :param vac_flux: Array of vacuum flux at the flux loops
        :param vac_tangent: Array of vacuum magnetic field at the B-probes
        :param G_flux: 3D array of Green's functions for the flux loops
        :param G_bprobe: 3D array of Green's functions for the B-probes
        :param noise_flux: Estimated uncertainty for flux loops [Webers]
        :param noise_tangent: Estimated uncertainty for B-probes [Tesla]
        :param noise_Ip: Estimated uncertainty for total plasma current [Amperes]
        :param g_constraint: None (default, behavior unchanged) or a dict describing a weak
                             (weighted) constraint on g = R*B_phi along the midplane row nz//2:
                               'r_idx'   : radial grid indices of the constrained points
                               'g'       : target g = R*B_phi at those points [T m]
                               'sigma_g' : uncertainty of the target g (scalar or array) [T m]
                               'It'      : TF coil current used for the vacuum g
        :return: Dictionary containing the optimized basis-function coefficients.
        """
        if len(np.diag(self.L)) != self.num_basis:
            raise ValueError("Unmatching shape between L and number of basis")

        # 1. Setup Weights (1 / sigma)

        w_total = self._setup_weights(
            flux_measured, tangent_measured,normal_measured,
            noise_flux, noise_tangent, noise_normal, noise_Ip
        )
        self.w_total = w_total
        
        # 2. Setup Basis Functions (Evaluated only inside the plasma)
        bases = self._setup_basis_functions(psi_n)
        self.bases = bases
        
        # 3. Build the Response Matrix (A)
        dA = self.grid.dr * self.grid.dz
        A_matrix = self._build_A(
            w_total, flux_measured, tangent_measured,
            G_flux, G_bprobe, dA, bases
            )
        self.A = A_matrix
            
        # 4. Prepare the Measurement Vector (b) -> Plasma signal only
        b_vector = self._subtract_vacuum_signal(
            flux_measured, tangent_measured, normal_measured, exp_Ip, 
            vac_flux, vac_tangent, vac_normal
            )
        self.b_vector = b_vector
        
        # 5. Apply Weights and Solve using SVD
        A_weighted = A_matrix * w_total[:, np.newaxis]
        b_weighted = b_vector * w_total
        self.A_weighted, self.b_weighted = A_weighted, b_weighted
        
        # 5b. Weak g constraint rows (soft rows weighted by 1/sigma, like the diagnostics).
        # Kept out of A_weighted/b_weighted so those keep their per-diagnostic row layout.
        if g_constraint is not None:
            A_g, b_g = self._build_g_rows(psi_n, **g_constraint)
        else:
            A_g, b_g = np.empty((0, self.num_basis)), np.empty(0)
        self.A_g, self.b_g = A_g, b_g

        # 6. Tikhonov Regularization (Ridge Pen=E[δψδψT]=μ02​GΣJ​GT.​alty) to prevent overfitting and improve stability
        # lambda_reg controls the strength of the penalty.     
        A_reg = np.vstack([A_weighted, A_g, self.lambda_reg * self.L])
        b_reg = np.concatenate([b_weighted, b_g, np.zeros(self.num_basis)])

        self.A_reg, self.b_reg = A_reg, b_reg

        # 7. least square on regularized matrix
        U, *_ = np.linalg.lstsq(A_reg, b_reg, rcond=-1)
        self.U = U
        popt = {
            **{f'alpha{i+1}': U[i] for i in range(self.num_pressure_basis)},
            **{f'beta{i+1}': U[i + self.num_pressure_basis] for i in range(self.num_toroidal_basis)}
        }

        return popt
    
    def calc_coeff_cov(self, U):

        residual = self.b_vector -  self.A @ self.U
        chi2 = np.sum((self.w_total * residual)**2)
        s2 = chi2 / (self.A.shape[0] - self.A.shape[1])
        # Weighted normal matrix
        normal_matrix = self.A.T @ np.diag(self.w_total**2) @ self.A

        # Covariance
        cov = np.linalg.inv(normal_matrix)

        return cov

    def calc_coeff_jacobian(self):
        """
        Construct the Jacobian H_U = dJ/dU.

        Returns
        -------
        H_u : ndarray
            Shape = (Ngrid, Ncoeff)

            Rows    : plasma grid points
            Columns : fitted coefficients
                    [alpha1 ... alphaNp beta1 ... betaNt]
        """

        R = self.grid.R.ravel()

        H_u = np.zeros((R.size, self.num_basis))

        # Pressure coefficients
        for k in range(self.num_pressure_basis):
            H_u[:, k] = self.bases[k].ravel()

        # Toroidal coefficients
        for k in range(self.num_toroidal_basis):
            idx = self.num_pressure_basis + k
            H_u[:, idx] = self.bases[idx].ravel()

        return H_u    

    def calc_psi_cov(self, G_plasma, H_u, cov_u, H_psi=None,cov_psi_prev=None,cov_cross=None):
        """
        Propagate covariance through one Picard iteration.

        Parameters
        ----------
        G_plasma : (N,N)
            Green matrix.

        H_u : (N,P)
            Jacobian of J with respect to fitted coefficients.

        cov_u : (P,P)
            Covariance of fitted coefficients.

        H_psi : (N,N), optional
            Jacobian of J with respect to normalized flux.

        cov_psi_prev : (N,N), optional
            Covariance of previous normalized flux.

        cov_cross : (P,N), optional
            Cross covariance Cov(U, psi_previous).

            Default: None (treated as zero).

        Returns
        -------
        cov_psi : (N,N)
            Covariance of reconstructed flux.
        """

        # Coefficient contribution
        cov_J = H_u @ cov_u @ H_u.T

        # Previous iteration contribution
        if H_psi is not None and cov_psi_prev is not None:
            cov_J += H_psi @ cov_psi_prev @ H_psi.T

        # Cross terms
        if (cov_cross is not None and H_psi is not None):
            cov_J += (
                H_u @ cov_cross @ H_psi.T
                + H_psi @ cov_cross.T @ H_u.T
            )

        # --------------------------------
        # Propagate through Green tensor
        #
        # psi = area * G(J)
        #
        # Cov(psi)=G Cov(J) G^T
        # --------------------------------
        N = self.grid.nr * self.grid.nz
        G = G_plasma.reshape(N, N)

        area = self.grid.dr * self.grid.dz

        cov_psi = area**2 * G @ cov_J @ G.T

        return cov_psi

    def calc_psi_sigma(self, G_plasma, H_u, cov_u):
        """
        Standard deviation of the reconstructed flux at every grid point.

        Equivalent to sqrt(diag(calc_psi_cov(G_plasma, H_u, cov_u))), but never forms
        the (N, N) covariance matrices: with N = nr*nz,

            diag(area^2 * G H_u cov_u H_u^T G^T) = area^2 * rowsum((G H_u cov_u) * (G H_u))

        which costs O(N^2 P) instead of O(N^3).

        Parameters
        ----------
        G_plasma : (nr, nz, nr, nz) or (N, N) Green matrix
        H_u      : (N, P) Jacobian of J with respect to fitted coefficients
        cov_u    : (P, P) covariance of fitted coefficients

        Returns
        -------
        sigma_psi : (nr, nz)
        """
        N = self.grid.nr * self.grid.nz
        area = self.grid.dr * self.grid.dz

        GH = G_plasma.reshape(N, N) @ H_u                       # (N, P)
        var_psi = area**2 * np.einsum('ip,pq,iq->i', GH, cov_u, GH)

        return np.sqrt(np.maximum(var_psi, 0.0)).reshape(self.grid.nr, self.grid.nz)

    def calc_J_sigma(self, H_u, cov_u):
        """
        Standard deviation of the current density at every grid point:
        sqrt(diag(H_u cov_u H_u^T)) without forming the (N, N) matrix. Shape (nr, nz).
        """
        var_J = np.einsum('ip,pq,iq->i', H_u, cov_u, H_u)

        return np.sqrt(np.maximum(var_J, 0.0)).reshape(self.grid.nr, self.grid.nz)

    def get_macroscopic_parameters(self, psi_total, psi_edge, vessel_mask=None):
        """
        Computes the macroscopic plasma parameters from the solved Grad-Shafranov equilibrium.
        :param psi_total: 2D array of the converged total poloidal flux (Webers)
        :param psi_edge: Edge flux value
        :param vessel_mask: Optional boolean mask array where True indicates points inside the vacuum vessel
        :return: A dictionary containing R_axis, Z_axis
        """
        grid = self.grid

        # Magnetic Axis (Assuming positive Ip Hill topology)
        if vessel_mask is not None: # If a vessel mask is provided, only consider points inside the vessel for finding the axis
            psi_masked = np.where(vessel_mask, psi_total, np.inf)
            axis_idx_R, axis_idx_Z = np.unravel_index(np.argmin(psi_masked), psi_total.shape)
        else:   # Otherwise, find the axis from the entire grid (This may cause issues if there are numerical artifacts outside the vessel)
            axis_idx_R, axis_idx_Z = np.unravel_index(np.argmin(psi_total), psi_total.shape)

        R_axis = grid.r_1d[axis_idx_R]
        Z_axis = grid.z_1d[axis_idx_Z]

        # 1. Extract the 1D radial flux profile passing exactly through the Z-axis
        psi_midplane = psi_total[:, axis_idx_Z]
        
        # 2. Find all R coordinates where the flux is greater than or equal to the edge flux
        # (This assumes a positive plasma current where psi_axis > psi_edge)
        inside_plasma_R = grid.r_1d[psi_midplane <= psi_edge]
        
        if len(inside_plasma_R) > 0:
            R_in = np.min(inside_plasma_R)
            R_out = np.max(inside_plasma_R)
            # Minor radius is half the total midplane width
            a_minor = (R_out - R_in) / 2.0
        else:
            # Failsafe if the plasma hasn't formed or the mask drops all points
            a_minor = 0.0 
        
        return {
            'R_axis': R_axis,
            'Z_axis': Z_axis,
            'a_minor': a_minor
        }
   
    def plot_flux_map(self, psi_total, psi_edge, machine=None, added_text=None, show_grid: bool = True, show_legend: bool = True, ax=None):
        """
        Plots the 2D poloidal flux map with the plasma LCFS and optional machine hardware.
        
        :param psi_total: 2D array of total poloidal flux
        :param psi_edge: The flux value at the separatrix or limiter boundary
        :param machine: TT1Machine object containing hardware geometry (optional)
        :param iteration: Current iteration number for the title (optional)
        :param show_wall: Boolean to toggle the vacuum vessel wall display
        :param show_limiter: Boolean to toggle the physical limiter display
        :param show_coils: Boolean to toggle the Poloidal Field (PF) coils display
        """
        grid = self.grid
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 8))
            created_fig = True

        else:
            fig = ax.figure
            created_fig = False

        # --- 1. Plot the Magnetic Flux Background ---
        contour = ax.contourf(grid.R, grid.Z, psi_total, levels=50, cmap='plasma')
        plt.colorbar(contour, ax=ax, label=r'Total Poloidal Flux $\psi$ (Webers)')

        # Highlight the Last Closed Flux Surface (LCFS)
        ax.contour(grid.R, grid.Z, psi_total, levels=[psi_edge], 
                   colors='white', linewidths=1, linestyles='--')

        # Mark the magnetic axis (Assuming positive Ip / Hill topology)
        axis_idx = np.unravel_index(np.argmax(psi_total, axis=None), psi_total.shape)
        r_axis, z_axis = grid.r_1d[axis_idx[0]], grid.z_1d[axis_idx[1]]
        ax.plot(r_axis, z_axis, 'w+', markersize=15, markeredgewidth=2, label='Magnetic Axis')

        # --- 2. Plot Machine Hardware (if provided) ---
        if machine is not None:
            machine.plot_geometry(ax=ax, show_legend=False)

        ax.set_xlabel('R (m)')
        ax.set_ylabel('Z (m)')
        if added_text:
            ax.set_title(f'Shot: {machine.shot}, Run: {machine.run} \n{added_text}')
        else:
            ax.set_title(f'Shot: {machine.shot}, Run: {machine.run} ')

        ax.grid(show_grid)
        ax.set_aspect('equal', adjustable='box')
        if show_legend:
            plt.legend(loc='upper left', bbox_to_anchor=(1.5, 1), frameon=False)
        
        if created_fig:
            plt.show()