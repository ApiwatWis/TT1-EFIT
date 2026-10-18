# -*- coding: utf-8 -*-
"""
Green's Function Matrix Generator for TT-1 Equilibrium Reconstruction.
Computes the axisymmetric magnetic response (psi, Br, Bz) using 
complete elliptic integrals.

@author: apiwat
"""

import numpy as np
from scipy.special import ellipk, ellipe
from tqdm import tqdm

from core.equilibrium_grid import EquilibriumGrid

class GreenMatrixGenerator:
    """
    Calculates the magnetic response at a diagnostic location (R_d, z_d) 
    due to a 1-Ampere, infinitesimally thin, axisymmetric circular 
    current ring at a source location (R_s, z_s).
    """
    
    def __init__(self):
        # Vacuum permeability (T.m/A)
        self.mu0 = 4 * np.pi * 1e-7

    def _calc_k_squared(self, R_s: float, z_s: float, R_d: float, z_d: float) -> float:
        """
        Calculates the geometric modulus k^2 for the elliptic integrals.
        """
        return (4 * R_s * R_d) / ((R_s + R_d)**2 + (z_d - z_s)**2)

    def psi_green(self, R_s, z_s, R_d, z_d):
        """
        Green's function for poloidal flux (Wb/A), broadcast over array inputs.
        Scalars in -> scalar out; arrays in -> array out (numpy broadcasting rules).
        """
        R_s, z_s, R_d, z_d = np.broadcast_arrays(
            *(np.asarray(a, dtype=float) for a in (R_s, z_s, R_d, z_d))
        )
 
        # Singular cases: source coincident with detector, or detector on the axis
        singular = (np.isclose(R_s, R_d) & np.isclose(z_s, z_d)) | np.isclose(R_d, 0.0)
 
        # Dummy k2 at singular points so ellipk/ellipe and the 1/k stay finite
        k2 = np.where(singular, 0.5, self._calc_k_squared(R_s, z_s, R_d, z_d))
        k = np.sqrt(k2)
        K = ellipk(k2)
        E = ellipe(k2)
 
        term1 = (2.0 - k2) * K - 2.0 * E
        factor = self.mu0 * np.sqrt(R_s * R_d) / k / (2.0 * np.pi)
        G = -factor * term1
 
        G = np.where(singular, 0.0, G)
        
        return G[()]   # 0-d array -> Python/numpy scalar; arrays pass through unchanged
 

    def b_field_green(self, R_s: float, z_s: float, R_d: float, z_d: float):
        """
        Calculates the Green's function for Magnetic Field components.
        Used for B-Probe (Mirnov coil) simulated signals.

        Note:
        $R_s$ (Major Radius): If you take a tape measure 
        from the exact center pole of the tokamak and walk horizontally outward 
        until you hit the PF coil wire, that distance is $R_s$. 
        It literally dictates how big the circular loop is.
        $z_s$ (Vertical Elevation): If you stand on the exact equatorial midplane ($z=0$) 
        directly under (or over) the coil, the distance straight up or down to the wire 
        is $z_s$. Positive values are above the midplane; negative values are below.
        
        Returns:
            (G_Br, G_Bz) (tuple): Radial and Vertical fields per Ampere (Tesla/A).
        """
        # Avoid singularity exactly on the wire
        if np.isclose(R_s, R_d) and np.isclose(z_s, z_d):
            return np.nan, np.nan
            
        # Handle field exactly on the central axis (R_d = 0)
        # B_r is 0 by symmetry, B_z reduces to standard loop formula
        if np.isclose(R_d, 0.0):
            Bz_on_axis = (self.mu0 * R_s**2) / (2 * (R_s**2 + (z_d - z_s)**2)**(1.5))
            return 0.0, Bz_on_axis

        z_diff = z_d - z_s
        alpha2 = (R_s - R_d)**2 + z_diff**2
        beta2  = (R_s + R_d)**2 + z_diff**2
        k2 = self._calc_k_squared(R_s, z_s, R_d, z_d)
        
        K = ellipk(k2)
        E = ellipe(k2)

        const = self.mu0 / (2 * np.pi * np.sqrt(beta2))
        
        # Vertical Field (Bz)
        term_bz = K + E * (R_s**2 - R_d**2 - z_diff**2) / alpha2
        Gb_z = const * term_bz

        # Radial Field (Br)
        term_br = -K + E * (R_s**2 + R_d**2 + z_diff**2) / alpha2
        Gb_r = const * (z_diff / R_d) * term_br

        return Gb_r, Gb_z
