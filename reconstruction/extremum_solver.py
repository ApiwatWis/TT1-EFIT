"""
Functions to find (R,Z) location of magnetic axis
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root, curve_fit

from core.equilibrium_grid import EquilibriumGrid
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root


class NewtonExtremum:
    """
    Find and analyze extrema of a 2D scalar field using Newton's method.

    The class constructs a bivariate spline representation of psi(R, Z),
    evaluates its gradient and Hessian, finds stationary points by solving:

        grad(psi) = 0

    and propagates uncertainty in psi into uncertainty of the extremum
    location.

    Parameters
    ----------
    psi : ndarray
        Two-dimensional scalar field with shape (nr, nz).

    grid : EquilibriumGrid
        Grid defining the R and Z coordinates.

    Attributes
    ----------
    psi : ndarray
        Current scalar field.

    spl : RectBivariateSpline
        Spline representation of psi.

    extremum : ndarray or None
        Coordinates [R, Z] of the stationary point.

    hessian_extremum : ndarray or None
        Hessian evaluated at the stationary point.

    Notes
    -----
    The location uncertainty follows:

        delta_x = -H^-1 delta(grad psi)

    giving:

        Sigma_x = H^-1 Sigma_grad H^-T

    """

    def __init__(self, psi, grid):
        self.grid = grid

        self.psi = None
        self.spl = None

        self.extremum = None
        self.hessian_extremum = None

        self.psi_basis = None
        self.cov_coeff = None

        self.update_psi(psi)


    def update_psi(self, psi):
        """
        Update the scalar field and rebuild the spline.

        Parameters
        ----------
        psi : ndarray
            Updated scalar field on the same grid.

        Notes
        -----
        Any previously calculated extremum or Hessian is discarded
        because they depend on the previous psi.
        """

        self.psi = psi

        self.spl = RectBivariateSpline(
            self.grid.r_1d,
            self.grid.z_1d,
            self.psi
        )

        # invalidate cached quantities
        self.extremum = None
        self.hessian_extremum = None


    def gradient(self, X):
        """
        Evaluate gradient of psi.

        Parameters
        ----------
        X : tuple
            Coordinates (R, Z).

        Returns
        -------
        ndarray
            [dpsi/dR, dpsi/dZ]
        """

        R, Z = X

        return np.array([
            self.spl.ev(R, Z, dx=1, dy=0),
            self.spl.ev(R, Z, dx=0, dy=1)
        ])


    def hessian(self, X):
        """
        Evaluate Hessian of psi.

        Parameters
        ----------
        X : tuple
            Coordinates (R, Z).

        Returns
        -------
        ndarray
            Hessian matrix:

            [[psi_RR, psi_RZ],
             [psi_ZR, psi_ZZ]]
        """

        R, Z = X

        return np.array([
            [self.spl.ev(R, Z, dx=2, dy=0), self.spl.ev(R, Z, dx=1, dy=1)],
            [self.spl.ev(R, Z, dx=1, dy=1), self.spl.ev(R, Z, dx=0, dy=2)]
        ])


    def find_extremum(self, X0):
        """
        Find stationary point using Newton's method.

        Parameters
        ----------
        X0 : tuple
            Initial guess (R, Z).

        Returns
        -------
        ndarray
            Coordinates [R, Z].

        Raises
        ------
        RuntimeError
            If solver fails.
        """

        result = root(
            self.gradient,
            X0,
            jac=self.hessian,
            tol=1e-3,
            method="lm"
        )

        if not result.success:
            raise RuntimeError(
                f"Newton solver failed: {result.message}"
            )

        self.extremum = result.x
        self.hessian_extremum = self.hessian(
            self.extremum
        )

        return self.extremum


    def is_maximum(self):
        """
        Check whether stationary point is a local maximum.

        Returns
        -------
        bool
            True if Hessian eigenvalues are negative.
        """

        if self.hessian_extremum is None:
            raise RuntimeError(
                "Run find_extremum() first."
            )

        eig = np.linalg.eigvalsh(
            self.hessian_extremum
        )

        return np.all(eig < 0)

    def _gradient_covariance_independent(self, sigma_psi):
        """
        Fallback: gradient covariance from independent per-point sigma_psi.

        NOTE: assumes psi errors at neighbouring grid points are independent,
        which overestimates the gradient error for smooth, correlated errors.
        Prefer the coefficient-covariance path.
 
        Uses central finite differences around the grid point
        nearest to the extremum.
 
        Parameters
        ----------
        sigma_psi : ndarray
            Standard deviation of psi.
 
        Returns
        -------
        ndarray
            Covariance matrix of:
 
                [psi_R, psi_Z]
        """
 
        if self.extremum is None:
            raise RuntimeError(
                "Run find_extremum() first."
            )
 
        R0, Z0 = self.extremum
 
        distance = np.sqrt(
            (self.grid.R - R0)**2 +
            (self.grid.Z - Z0)**2
        )
 
        i, j = np.unravel_index(
            np.argmin(distance),
            distance.shape
        )
 
        nr, nz = self.grid.nr, self.grid.nz
 
        # R direction (axis 0 because indexing='ij')
        # Use a central difference away from the boundary. At i==0 or
        # i==nr-1 there's no neighbor on one side (i-1 would silently wrap
        # around via negative indexing, and i+1 would raise IndexError at
        # the last row), so fall back to a one-sided difference there --
        # note the denominator becomes dr^2, not (2*dr)^2, since a
        # one-sided difference only spans a single grid spacing.
        if 0 < i < nr - 1:
            var_dpsi_dR = (
                sigma_psi[i+1, j]**2 +
                sigma_psi[i-1, j]**2
            ) / (2*self.grid.dr)**2
        elif i == 0:
            var_dpsi_dR = (
                sigma_psi[i+1, j]**2 +
                sigma_psi[i, j]**2
            ) / self.grid.dr**2
        else:  # i == nr - 1
            var_dpsi_dR = (
                sigma_psi[i, j]**2 +
                sigma_psi[i-1, j]**2
            ) / self.grid.dr**2
 
        # Z direction (axis 1) -- same one-sided fallback at j==0 / j==nz-1
        if 0 < j < nz - 1:
            var_dpsi_dZ = (
                sigma_psi[i, j+1]**2 +
                sigma_psi[i, j-1]**2
            ) / (2*self.grid.dz)**2
        elif j == 0:
            var_dpsi_dZ = (
                sigma_psi[i, j+1]**2 +
                sigma_psi[i, j]**2
            ) / self.grid.dz**2
        else:  # j == nz - 1
            var_dpsi_dZ = (
                sigma_psi[i, j]**2 +
                sigma_psi[i, j-1]**2
            ) / self.grid.dz**2
 
        return np.array([
            [var_dpsi_dR, 0.0],
            [0.0, var_dpsi_dZ]
        ])


    def set_coefficient_model(self, psi_basis, cov_coeff):
        """
        Store the plasma basis responses and coefficient covariance used by
        the coefficient-covariance uncertainty propagation.

        Once set, gradient_covariance / location_covariance / location_error
        keep their original call signature and use this model instead of the
        independent-noise finite-difference formula.

        Parameters
        ----------
        psi_basis : ndarray, shape (nr, nz, K)
            Plasma psi response per unit coefficient for each basis function
            (plasma part only; coil contribution treated as known).
        cov_coeff : ndarray, shape (K, K)
            Covariance of the fitted coefficients.
        """
        self.psi_basis = np.asarray(psi_basis)
        self.cov_coeff = np.asarray(cov_coeff)

    def _gradient_covariance_from_coeffs(self, psi_basis, cov_coeff):
        """
        Sigma_grad = Jg Sigma_c Jg^T with Jg[:, k] = grad psi_k at extremum.
        """
        R0, Z0 = self.extremum
        K = psi_basis.shape[-1]

        Jg = np.empty((2, K))
        for k in range(K):
            spl_k = RectBivariateSpline(
                self.grid.r_1d,
                self.grid.z_1d,
                psi_basis[..., k]
            )
            Jg[0, k] = spl_k.ev(R0, Z0, dx=1, dy=0)
            Jg[1, k] = spl_k.ev(R0, Z0, dx=0, dy=1)

        return Jg @ cov_coeff @ Jg.T

    def gradient_covariance(self, sigma_psi=None, psi_basis=None, cov_coeff=None):
        """
        Calculate covariance of [psi_R, psi_Z] at the extremum.

        If a coefficient model is available (passed via psi_basis/cov_coeff
        or stored with set_coefficient_model), the covariance is propagated
        from the coefficient covariance, which keeps the correlation between
        grid points. Otherwise it falls back to the independent-noise
        finite-difference formula using sigma_psi.

        Parameters
        ----------
        sigma_psi : ndarray, optional
            Standard deviation of psi (used only by the fallback).
        psi_basis : ndarray (nr, nz, K), optional
        cov_coeff : ndarray (K, K), optional

        Returns
        -------
        ndarray, shape (2, 2)
        """

        if self.extremum is None:
            raise RuntimeError(
                "Run find_extremum() first."
            )

        psi_basis = self.psi_basis if psi_basis is None else psi_basis
        cov_coeff = self.cov_coeff if cov_coeff is None else cov_coeff

        if psi_basis is not None and cov_coeff is not None:
            return self._gradient_covariance_from_coeffs(psi_basis, cov_coeff)

        if sigma_psi is None:
            raise ValueError(
                "Provide sigma_psi, or psi_basis and cov_coeff "
                "(or call set_coefficient_model)."
            )
        return self._gradient_covariance_independent(sigma_psi)


    def location_covariance(self, sigma_psi=None, psi_basis=None, cov_coeff=None):
        """
        Propagate psi uncertainty into extremum location covariance.

            Sigma_x = H^-1 Sigma_grad H^-T

        Parameters
        ----------
        sigma_psi : ndarray, optional
            Standard deviation of psi (fallback path only).
        psi_basis, cov_coeff : optional
            Coefficient model; see gradient_covariance.

        Returns
        -------
        ndarray
            Covariance matrix:

            [[Var(R), Cov(R,Z)],
             [Cov(Z,R), Var(Z)]]
        """

        if self.extremum is None:
            raise RuntimeError(
                "Run find_extremum() first."
            )

        cov_grad = self.gradient_covariance(
            sigma_psi, psi_basis, cov_coeff
        )

        Hinv = np.linalg.inv(
            self.hessian_extremum
        )

        return (
            Hinv
            @ cov_grad
            @ Hinv.T
        )


    def location_error(self, sigma_psi=None, psi_basis=None, cov_coeff=None):
        """
        Return 1-sigma uncertainty of extremum location.

        Parameters
        ----------
        sigma_psi : ndarray, optional
            Standard deviation of psi (fallback path only).
        psi_basis, cov_coeff : optional
            Coefficient model; see gradient_covariance.

        Returns
        -------
        ndarray
            [sigma_R, sigma_Z]
        """

        covariance = self.location_covariance(
            sigma_psi, psi_basis, cov_coeff
        )

        return np.sqrt(
            np.diag(covariance)
        )




# NOTE: All methods are sensitive to noise. Add regularization or smoothing
def naive_peak(
    psi: np.ndarray,
    grid: EquilibriumGrid
    ):
    """
    Extract the coordinates of the maximum value in a two-dimensional field.

    The maximum is determined from the discrete values of ``psi`` on the
    computational grid. The returned coordinates can be used as an initial
    guess for a refinement procedure, such as Newton's method.

    :param psi:
        Two-dimensional array containing the scalar field.
    :param grid:
        Equilibrium grid containing the corresponding spatial coordinates.

    :return:
        Tuple ``(R, Z)`` giving the coordinates of the maximum value of
        ``psi`` on the discrete grid.
    """

    i, j = np.unravel_index(np.argmax(psi), psi.shape)
    R_axis, Z_axis = grid.R[i,j], grid.Z[i,j]

    return (R_axis, Z_axis)

# NOTE: newton solver is sensitive to initial guess
def newton_peak(
    psi: np.ndarray,
    grid: EquilibriumGrid,
    X0: tuple[float] = (0.65, 0),
    ):
    """
    Locate a extremum point of the poloidal flux using Newton's method.

    A bivariate spline is fitted to the flux field, and its gradient and
    Hessian are supplied to SciPy's multidimensional Newton solver to solve
    ``∇ψ(R, Z) = 0``.

    :param psi:
        Two-dimensional array containing the poloidal flux.
    :param grid:
        Equilibrium grid defining the radial and vertical coordinates.
    :param X0:
        Initial guess ``(R, Z)`` for the Newton solver.

    :return:
        Coordinates ``(R, Z)`` of the stationary point nearest ``X0``.
    """

    # Construct a spline interpolant of the flux on the equilibrium grid.
    r_grid, z_grid = grid.r_1d, grid.z_1d
    spl = RectBivariateSpline(r_grid, z_grid, psi)

    def grad(X):
        """Evaluate the gradient of psi at X = (R, Z)."""
        R, Z = X

        dpsi_dR = spl.ev(R, Z, dx=1, dy=0)
        dpsi_dZ = spl.ev(R, Z, dx=0, dy=1)

        return np.array([dpsi_dR, dpsi_dZ])

    def hess(X):
        """Evaluate the Hessian of psi at X = (R, Z)."""
        R, Z = X

        return np.array([
            [spl.ev(R, Z, dx=2, dy=0), spl.ev(R, Z, dx=1, dy=1)],
            [spl.ev(R, Z, dx=1, dy=1), spl.ev(R, Z, dx=0, dy=2)],
        ])

    # Solve grad(psi) = 0 using Newton's method.
    res = root(grad, X0, jac=hess, tol=1e-3, method='lm')

    # raise error if result is not maximum

    # if not res.success:
    #     raise RuntimeError(res.message)
    
    # H = hess(res.x)
    # if not np.all(np.linalg.eigvalsh(H) < 0):
        # raise RuntimeError("Stationary point is not a local maxima, adjust X0")

    return res.x, hess

def paraboloid(X, ax, ay, x0, y0, z0):
    x, y = X
    return ax * (x - x0)**2 + ay * (y - y0)**2 + z0

def gaussian(X, A, sigma_x, sigma_y, x0, y0, z0):
    x, y = X
    return (
        A * np.exp(
            -(
                (x - x0)**2 / (2 * sigma_x**2) + (y - y0)**2 / (2 * sigma_y**2)
            )
        ) + z0
    )

def fit_peak(
    psi: np.ndarray, grid:EquilibriumGrid, init_guess: tuple[float], sigma,
    func=paraboloid, i_window:int = 20, j_window:int = 20,
    ):
    """
    Fit a 2D surface to the local peak of a scalar field.

    The model is fitted to a rectangular window centered on the global
    maximum of `psi` using nonlinear least squares.

    Parameters
    ----------
    psi : ndarray
        Two-dimensional scalar field containing the peak to be fitted.
    grid : EquilibriumGrid
        Grid object defining the coordinates of `psi`. It must provide
        the coordinate arrays `grid.R` and `grid.Z` with the same shape
        as `psi`.
    init_guess : tuple of float
        Initial parameter estimates passed to `scipy.optimize.curve_fit`.
        The required parameters depend on the model function `func`.
    func : callable, optional
        Model function to fit. It must have the signature

            func((R, Z), *params)

        and return the model values at the supplied coordinates.
        Defaults to `paraboloid`.
    i_window : int, optional
        Half-width of the fitting window in the first array dimension.
        The fitting region spans approximately ``2 * i_window`` grid
        points in this direction. Default is 10.
    j_window : int, optional
        Half-width of the fitting window in the second array dimension.
        The fitting region spans approximately ``2 * j_window`` grid
        points in this direction. Default is 10.

    Returns
    -------
    popt : ndarray
        Optimal values of the fitted model parameters.
    pcov : ndarray
        Estimated covariance matrix of the fitted parameters.

    Notes
    -----
    The fitting window is clipped to the grid boundaries when the peak
    lies near an edge. The interpretation of the fitted parameters
    depends on the model function supplied via `func`.
    """

    # 1. Find peak index
    peak_idx = np.unravel_index(np.argmax(psi), psi.shape)
    i_peak, j_peak = peak_idx

    # 2. Define local fitting window
    i_min = max(0, i_peak - i_window)
    i_max = min(grid.nr, i_peak + i_window)

    j_min = max(0, j_peak - j_window)
    j_max = min(grid.nz, j_peak + j_window)

    # 3. Extract local data
    s = (slice(i_min,i_max),slice(j_min,j_max))

    R_local, Z_local = grid.R[s], grid.Z[s]
    psi_local = psi[s]

    # 4. Flatten for cure_fit
    xdata = np.vstack((R_local.ravel(), Z_local.ravel()))
    zdata = psi_local.ravel()

    # 5. Fit
    popt, pcov = curve_fit(
        func,
        xdata,
        zdata,
        p0=init_guess,
        sigma=sigma[s].ravel(),
        absolute_sigma=True
        )

    return popt, pcov

if __name__ == '__main__':
    import pickle
    from matplotlib import pyplot as plt
    import pandas as pd
    from tqdm import tqdm

    from data_io.tt1_data_handling import TT1Machine
    from core.EFIT import EFIT

    # region setup solver object

    tt1 = TT1Machine(shot=1641, run=1003)
    solver = EFIT(tt1)

    snapshot = solver.load_snapshot(time = 360 / 1000.0)
    solver.max_iterations = 100

    with open("G_coils_matrix/1641.pkl", "rb") as f:
        solver.G_coils_matrix = pickle.load(f)

    # --- setup optimization weights ---
    solver.noise_flux = lambda exp_flux: (
        10**round(np.log10(np.max(np.abs(exp_flux)))) *
        np.array([np.inf, np.inf, np.inf, np.inf, np.inf])
    )

    solver.noise_bprobe = lambda exp_bprobe: (
        10**round(np.log10(np.max(np.abs(exp_bprobe)))) * 
        np.array([1,1,1,1,1,1,1,1,1,1,1,1])
    )

    solver.noise_Ip = lambda exp_Ip: (
        10**round(np.log10(np.max(np.abs(exp_Ip)))) * np.inf
    )

    # --- setup basis function ---
    n_pressure = 4
    n_toroidal = 2
    solver.plasma.set_basis(
        pressure_basis=[
            lambda R_in, psi_in, i=i: R_in * (psi_in**(i-1) - psi_in**i) 
            for i in range(1, n_pressure+1)
        ],
        
        toroidal_basis=[
            lambda R_in, psi_in, i=i: 1/(solver.plasma.mu0*R_in) * (psi_in**(i-1) - psi_in**i)
            for i in range(1,n_toroidal+1)
            ]
    )

    # endregion

    # --- create psi surface ---
    optimization_history:dict = solver.picard_optimization(
        prev_R=solver.R_center_vessel,
        prev_Z=solver.Z_center_vessel,
        verbose=True,
    )

    # --- figure to visualize result ---
    fig, ax = plt.subplots(1,1)

    pcm = ax.pcolormesh(solver.grid.R, solver.grid.Z, solver.psi_i_plasma)
    fig.colorbar(pcm, ax=ax, label=r'$\psi$')

    # region test naive_peak
    R_axis, Z_axis = naive_peak(solver.psi_i_plasma, solver.grid)
    ax.scatter(
        R_axis, Z_axis,
        marker = "^", color = "blue", label= "extract max"
    )
    # endregion

    # region test newton solver

    # use naive_peak as initial guess
    R_axis, Z_axis = newton_peak(solver.psi_i_plasma, solver.grid, X0=(R_axis,Z_axis))

    ax.scatter(
        R_axis, Z_axis,
        marker = "X", color = "red", label= "Newton"
    )
    # endregion

    # # region test parabolic fitting
    # (_, _, R_axis, Z_axis, _), _ = fit_peak(solver.psi_i_plasma, solver.grid, init_guess=[1,1,0.65,0,0], func=paraboloid)
    # ax.scatter(
    #     R_axis, Z_axis,
    #     marker = "+", color = "black", label= "Paraboloid"
    # )
    # # endregion

    # # region test gaussian fitting
    # (_, _, _, R_axis, Z_axis, _), _ = fit_peak(solver.psi_i_plasma, solver.grid, init_guess=[10,0.05,0.05,0.65,0.0,0.0], func=gaussian)
    # ax.scatter(
    #     R_axis, Z_axis,
    #     marker = "o", color = "green", label= "Gaussian"
    # )
    # endregion
    ax.legend()
    plt.show()

    # region compare result in time series
    time_series = np.linspace(0,440,100)

    results = []
    grid = solver.grid

    for t in tqdm(time_series):
        solver.update_params(new_time=t / 1000.0)

        solver.picard_optimization(
            prev_R=solver.R_center_vessel,
            prev_Z=solver.Z_center_vessel,
            verbose=False,
        )

        psi = solver.psi_i_plasma

        # Naive peak
        R_naive, Z_naive = naive_peak(psi, grid)

        # Newton (initialized from naive)
        R_newton, Z_newton = newton_peak(
            psi, grid,
            X0=(R_naive, Z_naive)
        )

        # # Paraboloid fit
        # (_, _, R_para, Z_para, _), _ = fit_peak(
        #     psi,
        #     grid,
        #     init_guess=[1, 1, R_naive, Z_naive, psi.max()],
        #     func=paraboloid,
        # )

        # # Gaussian fit
        # (_, _, _, R_gauss, Z_gauss, _), _ = fit_peak(
        #     psi,
        #     grid,
        #     init_guess=[
        #         psi.max() - psi.min(),  # amplitude
        #         0.05,                   # sigma_R
        #         0.05,                   # sigma_Z
        #         R_naive,
        #         Z_naive,
        #         psi.min(),              # offset
        #     ],
        #     func=gaussian,
        # )

        results.append({
            "time": t,
            "R_naive": R_naive,
            "Z_naive": Z_naive,
            "R_newton": R_newton,
            "Z_newton": Z_newton,
            # "R_paraboloid": R_para,
            # "Z_paraboloid": Z_para,
            # "R_gaussian": R_gauss,
            # "Z_gaussian": Z_gauss,
        })

    df = pd.DataFrame(results).set_index("time")

    fig, (ax_R, ax_Z) = plt.subplots(
        2, 1,
        figsize=(8, 6),
        sharex=True,
        constrained_layout=True,
    )

    # R-axis comparison
    df.filter(like="R_").plot(ax=ax_R)
    ax_R.set_ylabel(r"$R_{\rm axis}$")
    ax_R.set_title("Comparison of Magnetic Axis Estimation Methods")
    ax_R.grid(True)
    ax_R.legend(title="Method")

    # Z-axis comparison
    df.filter(like="Z_").plot(ax=ax_Z)
    ax_Z.set_xlabel("Iteration")
    ax_Z.set_ylabel(r"$Z_{\rm axis}$")
    ax_Z.grid(True)
    ax_Z.legend(title="Method")

    plt.show()
    # endregion