import numpy as np

class EquilibriumGrid:
    """
    Defines the 2D computational domain (R, Z) for the Grad-Shafranov solver.
    """
    def __init__(self, r_min: float, r_max: float, nr: int, 
                       z_min: float, z_max: float, nz: int):
        self.r_min = r_min
        self.r_max = r_max
        self.z_min = z_min
        self.z_max = z_max
        
        self.nr = nr
        self.nz = nz
        
        # Grid spacing
        self.dr = (r_max - r_min) / (nr - 1)
        self.dz = (z_max - z_min) / (nz - 1)
        self.dA = self.dr * self.dz
        
        # 1D Coordinate Arrays (Nodes)
        self.r_1d = np.linspace(r_min, r_max, nr)
        self.z_1d = np.linspace(z_min, z_max, nz)
        
        # 2D Meshgrid (indexing='ij' ensures dimensions are [R, Z])
        self.R, self.Z = np.meshgrid(self.r_1d, self.z_1d, indexing='ij')

    def print_specs(self):
        """Prints the specifications of the generated grid."""
        print(f"--- Equilibrium Grid Specs ---")
        print(f"R-Domain: [{self.r_min:.3f}, {self.r_max:.3f}] m  (dR = {self.dr:.4f} m)")
        print(f"Z-Domain: [{self.z_min:.3f}, {self.z_max:.3f}] m  (dZ = {self.dz:.4f} m)")
        print(f"Resolution: {self.nr} x {self.nz} ({self.nr * self.nz} total nodes)")