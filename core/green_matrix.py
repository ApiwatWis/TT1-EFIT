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


# TODO: implement vectorized functions listed below

def b_field_green(R_s, z_s, R_d, z_d):
    mu_0 = 4 * np.pi * 1e-7

    singular = np.isclose(R_s, R_d) & np.isclose(z_s, z_d)
    axis = np.isclose(R_d, 0.0) & ~singular

    z_diff = z_d - z_s

    alpha2 = (R_s - R_d)**2 + z_diff**2
    beta2  = (R_s + R_d)**2 + z_diff**2

    k2 = 4 * R_s * R_d / beta2

    K = ellipk(k2)
    E = ellipe(k2)

    const = mu_0 / (2 * np.pi * np.sqrt(beta2))

    Gb_z = const * (
        K + E * (R_s**2 - R_d**2 - z_diff**2) / alpha2
    )

    Gb_r = const * (z_diff / R_d) * (
        -K + E * (R_s**2 + R_d**2 + z_diff**2) / alpha2
    )

    # axis correction
    Gb_r = np.where(axis, 0.0, Gb_r)

    Gb_z = np.where(
        axis,
        mu_0 * R_s**2 /
        (2 * (R_s**2 + z_diff**2)**1.5),
        Gb_z
    )

    # singularity correction
    Gb_r = np.where(singular, np.nan, Gb_r)
    Gb_z = np.where(singular, np.nan, Gb_z)

    return Gb_r, Gb_z

def green_matrix(R_d, Z_d, grid):
    mu0 = 4*np.pi*1e-7
    
    R, Z = grid.R, grid.Z
    
    k2 = 4*R*R_d/((R + R_d)**2 + (Z - Z_d)**2)
    # Avoid numerical issues at k2=1
    k2 = np.clip(k2)
    k = np.sqrt(k2)
    
    term1 = mu0 * np.sqrt(R*R_d)/k
    term2 = (2-k2)*ellipk(k2) - 2*ellipe(k2)
    
    G_matrix = term1 * term2
    return G_matrix


def gen_plasma_response(grid: EquilibriumGrid, gm: GreenMatrixGenerator):
    """
    Generate plasma response matrix of given grid and save as .npy file
    """
    filename = f'tt1_plasma_response_{grid.nr}x{grid.nz}.npy'

    G_matrix = np.zeros((grid.nr, grid.nz, grid.nr, grid.nz))
    for i_s in tqdm(range(grid.nr), desc = "Calculating G_matrix: "):
        for j_s in range(grid.nz):
            R_s = grid.r_1d[i_s]
            z_s = grid.z_1d[j_s]
            for i_d in range(grid.nr):
                for j_d in range(grid.nz):
                    R_d = grid.r_1d[i_d]
                    z_d = grid.z_1d[j_d]
                    G_matrix[i_s, j_s, i_d, j_d] = gm.psi_green(R_s, z_s, R_d, z_d)
    
    print(f'saving matrix to {filename}')
    np.save(filename, G_matrix)
    return G_matrix

if __name__ == '__main__':
    # Quick sanity check
    # gm = GreenMatrixGenerator()
    # br, bz = gm.b_field_green(R_s=0.5, z_s=0.0, R_d=0.0, z_d=0.0)
    # print(f"Sanity Check - B-field at center of a 0.5m ring: Bz = {bz:.2e} T/A (Expected: 1.26e-06)")
    
    grid = EquilibriumGrid(
        r_min=0.4, r_max=0.9, nr=64,
        z_min=-0.2, z_max=0.2, nz=64
    )
    grid.print_specs()

    gm = GreenMatrixGenerator()

    gen_plasma_response(grid, gm)