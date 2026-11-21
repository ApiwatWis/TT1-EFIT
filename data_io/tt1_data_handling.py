# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 10:00:00 2026

@author: apiwat
"""

import numpy as np
from dataclasses import dataclass, field
from scipy.interpolate import interp1d
import imas
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# -------------------------------------------------------------------------------------------------
# --- Data Structures for TT-1 Data Handling ---
# -------------------------------------------------------------------------------------------------

@dataclass
class SensorGeometry:
    """IMAS-compliant data structure for sensor geometry."""
    r: float
    z: float
    angle_pol: float = 0.0
    angle_tor: float = 0.0
    name: str = ""

@dataclass
class SensorData:
    """IMAS-compliant data structure for sensor time-series data."""
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    data: np.ndarray = field(default_factory=lambda: np.array([]))

@dataclass
class FluxLoop:
    """IMAS-compliant data structure for a single flux loop."""
    identifier: str
    position: list[SensorGeometry]
    measure: SensorData

@dataclass
class HCN:
    """IMAS-compliant data structure for a single flux loop."""
    identifier: str
    position1: SensorGeometry
    position2: SensorGeometry
    measure: SensorData
    len_los: float

@dataclass
class Interferometer:
    hcns: list[HCN] = field(default_factory=list)

@dataclass
class BProbe:
    """IMAS-compliant data structure for a single magnetic probe."""
    identifier: str
    position: SensorGeometry
    measure: SensorData

@dataclass
class MagneticsIDS:
    """IMAS-compliant data structure for magnetics data."""
    flux_loop: list[FluxLoop] = field(default_factory=list)
    voltage_loop: list[FluxLoop] = field(default_factory=list)
    b_field_pol_probe: list[BProbe] = field(default_factory=list)
    b_field_tor_probe: list[BProbe] = field(default_factory=list)
    ip: list[SensorData] = field(default_factory=list)

@dataclass
class CoilElement:
    """IMAS-compliant data structure for a single coil element."""
    r: float
    z: float
    dr: float
    dz: float
    area: float

@dataclass
class PFCoil:
    """IMAS-compliant data structure for a single PF coil."""
    name: str
    element: list[CoilElement]
    current: SensorData
    turns: int = 1

@dataclass
class PFActiveIDS:
    """IMAS-compliant data structure for active PF coils."""
    coil: list[PFCoil] = field(default_factory=list)

@dataclass
class WallElement:
    """IMAS-compliant data structure for a wall element (limiter or vessel)."""
    name: str = ""
    r: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))

@dataclass
class WallIDS:
    """IMAS-compliant data structure for the vacuum vessel wall."""
    vessel: list[WallElement] = field(default_factory=list)
    limiter: list[WallElement] = field(default_factory=list)

# -------------------------------------------------------------------------------------------------
# --- Main Class for TT-1 Data Handling ---
# -------------------------------------------------------------------------------------------------

class TT1Machine:
    """
    A class to handle TT-1 data, including loading from IMAS and providing snapshots.
    """
    def __init__(self, shot: int, run: int = 1001, path_exp_data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_data")):
        """
        Initializes the TT1Machine with empty data structures and database info.
        
        :param shot: The shot number.
        :param run: The run number, defaults to 1001.
        :param path_exp_data: The path to "exp_data" directory
        """
        self.shot = shot
        self.run = run
        self.pf_active = PFActiveIDS()
        self.tf = SensorData()
        self.magnetics = MagneticsIDS()
        self.interferometer = Interferometer()
        self.eletron_temperature = SensorData()
        self.wall = WallIDS()
        self.user = 'apiwat'
        self.machine = 'tt1'
        self.path = os.path.join(path_exp_data, str(self.shot), str(self.run))

    def load_discharge(self):
        """
        Loads discharge data from the IMAS database.
        """
        try:
            db_entry = imas.DBEntry(f"imas:hdf5?path={self.path}", "r")

            # Fetch PF active coils data
            pf_active_ids = db_entry.get('pf_active')
            for coil_data in pf_active_ids.coil:
                elements = [
                    CoilElement(
                        r=float(elem.geometry.rectangle.r), 
                        z=float(elem.geometry.rectangle.z), 
                        dr=float(elem.geometry.rectangle.width), 
                        dz=float(elem.geometry.rectangle.height),
                        area=float(elem.geometry.rectangle.width) * float(elem.geometry.rectangle.height)
                    ) for elem in coil_data.element
                ]
                pf_coil = PFCoil(
                    name=coil_data.name,
                    element=elements,
                    current=SensorData(
                        time=coil_data.current.time,
                        data=coil_data.current.data
                    ),
                    turns=coil_data.element[0].turns_with_sign
                )
                
                self.pf_active.coil.append(pf_coil)

            # Fetch Toroidal Field (TF) coils data
            tf_ids = db_entry.get('tf')
            self.tf = SensorData(
                time=tf_ids.time,
                data=tf_ids.coil[0].current.data
            )

            # Fetch magnetics data
            magnetics_ids = db_entry.get('magnetics')
            for i, fl_data in enumerate(magnetics_ids.flux_loop):
                positions = [SensorGeometry(r=float(pos.r), z=float(pos.z), angle_tor=float(pos.phi)) for pos in fl_data.position]
                flux_loop = FluxLoop(
                    identifier=getattr(fl_data, 'name', f"F{i}"),
                    position=positions,
                    measure=SensorData(
                        time=fl_data.flux.time, 
                        data=fl_data.flux.data 
                    )
                )
                self.magnetics.flux_loop.append(flux_loop)

            # voltage loop (same diagnostic as flux different signal)
            for i, vp_data in enumerate(magnetics_ids.flux_loop):
                positions = [SensorGeometry(r=float(pos.r), z=float(pos.z), angle_tor=float(pos.phi)) for pos in vp_data.position]
                voltage_loop = FluxLoop(
                    identifier=getattr(vp_data, 'name', f"F{i}"),
                    position=positions,
                    measure=SensorData(
                        time=vp_data.voltage.time, 
                        data=vp_data.voltage.data 
                    )
                )
                self.magnetics.voltage_loop.append(voltage_loop)

            for i, bp_data in enumerate(magnetics_ids.b_field_pol_probe):

                probe_name = f"GBP{i+1}T" if i < 12 else f"GBP{i+i}N"
                b_probe = BProbe(
                    identifier=getattr(bp_data, 'name', probe_name),
                    position=SensorGeometry(
                        r=float(bp_data.position.r),
                        z=float(bp_data.position.z),
                        angle_pol=float(getattr(bp_data, 'poloidal_angle', None)),   
                        angle_tor=float(getattr(bp_data, 'toroidal_angle', None))    
                    ),
                    measure=SensorData(
                        time=bp_data.field.time,
                        data=bp_data.field.data
                    )
                )

                if i < 12: self.magnetics.b_field_pol_probe.append(b_probe)
                else: self.magnetics.b_field_tor_probe.append(b_probe)

            # Fetch plasma current (IP)
            for i in range(2):
                try:
                    if hasattr(magnetics_ids, 'method') and len(magnetics_ids.method) > i and len(magnetics_ids.method[i].ip.data) > 0:
                        ip_node = magnetics_ids.method[i].ip
                        self.magnetics.ip.append(SensorData(time=np.array(ip_node.time), data=np.array(ip_node.data)))
                    elif hasattr(magnetics_ids, 'ip') and len(magnetics_ids.ip) > i and len(magnetics_ids.ip[i].data) > 0:
                        ip_node = magnetics_ids.ip[i]
                        self.magnetics.ip.append(SensorData(time=np.array(ip_node.time), data=np.array(ip_node.data)))
                except (IndexError, AttributeError):
                    pass

            # Fetch HCN data (unit in 1/m3)
            hcn_ids = db_entry.get('interferometer')
            for i, hcn_data in enumerate(hcn_ids.channel):
                position1 = SensorGeometry(
                    r=float(hcn_data.line_of_sight.first_point.r),
                    z=float(hcn_data.line_of_sight.first_point.z),
                    angle_tor=float(hcn_data.line_of_sight.first_point.phi))
                    
                position2 = SensorGeometry(
                    r=float(hcn_data.line_of_sight.second_point.r),
                    z=float(hcn_data.line_of_sight.second_point.z),
                    angle_tor=float(hcn_data.line_of_sight.second_point.phi))
                
                hcn = HCN(
                    identifier=getattr(hcn_data, 'name'),
                    position1=position1,
                    position2=position2,
                    measure=SensorData(
                        time=hcn_data.n_e_line_average.time,
                        data=hcn_data.n_e_line_average.data,
                    ),
                    len_los=np.abs(position1.z - position2.z)
                )
                self.interferometer.hcns.append(hcn)

            # Fetch wall data
            wall_ids = db_entry.get('wall')
            if len(wall_ids.description_2d) > 0:
                desc_2d = wall_ids.description_2d[0]
                
                # Limiter
                for i, lim in enumerate(desc_2d.limiter.unit):
                    if len(lim.outline.r) > 0:
                        self.wall.limiter.append(WallElement(
                            name=getattr(lim, 'name', f'limiter_{i}'),
                            r=np.array(lim.outline.r),
                            z=np.array(lim.outline.z)
                        ))
                
                # Vessel
                for i, ves in enumerate(desc_2d.vessel.unit):
                    if hasattr(ves, 'annular') and hasattr(ves.annular, 'centreline') and len(ves.annular.centreline.r) > 0:
                        self.wall.vessel.append(WallElement(
                            name=getattr(ves, 'name', f'vessel_{i}'),
                            r=np.array(ves.annular.centreline.r),
                            z=np.array(ves.annular.centreline.z)
                        ))

            db_entry.close()

        except Exception as e:
            raise RuntimeError(
                f"Failed to load discharge data for shot {self.shot}, run {self.run}: {e}"
            ) from e

    def _build_interp_cache(self):
        """Build interpolation functions once."""
        if hasattr(self, "_interp_cache"):
            return

        def build(signals):
            return [interp1d(s.time, s.data,
                            bounds_error=False,
                            fill_value="extrapolate")
                    for s in signals if s.time.size]

        self._interp_cache = {
            "pf": build([c.current for c in self.pf_active.coil]),
            "flux": build([f.measure for f in self.magnetics.flux_loop]),
            "volt": build([v.measure for v in self.magnetics.voltage_loop]),
            "btan": build([b.measure for b in self.magnetics.b_field_pol_probe]),
            "bnorm": build([b.measure for b in self.magnetics.b_field_tor_probe]),
            "ip": build(self.magnetics.ip),
            "hcn": build([h.measure for h in self.interferometer.hcns]),
            "it": interp1d(self.tf.time, self.tf.data,
                        bounds_error=False,
                        fill_value="extrapolate"),
        }

    def _interp_group(self, key, t):
        return np.stack([f(t) for f in self._interp_cache[key]], axis=-1)

    def _correct_ip_hdf(self, pf, ip):
        """
        Corrects the Rogowski-measured Ip for the contribution of the HDF
        (horizontal displacement field) coil currents, which couple into
        the Ip measurement. Each HDF coil's current, weighted by its
        (signed) turns and an empirical factor of 5, is summed; the
        absolute value of that sum is added back to the measured Ip.

        :param pf: Interpolated PF coil currents, shape (..., n_pf_coils).
        :param ip: Interpolated Ip, shape (..., 1).
        :return: Corrected Ip, same shape as ip.
        """
        hdf_idx = [i for i, coil in enumerate(self.pf_active.coil) if "hdf" in coil.name]
        hdf_turns = np.array([self.pf_active.coil[i].turns for i in hdf_idx])
        hdf_sum_current = np.sum(pf[..., hdf_idx] * hdf_turns * 5, axis=-1)

        ip_corrected = ip.copy()
        ip_corrected[..., 0] += np.abs(hdf_sum_current)
        return ip_corrected

    def get_snapshot(self, time_point: float | np.array[float], FlipIVF=False, FlipHDF=False):
        """
        Interpolates the data at a specific time point.
        
        :param time_point: The time in seconds to interpolate the data at. [s] (can be time step or time series)
        :param FlipIVF: Whether to flip the IVF data.
        :return: A dictionary with interpolated values for PF currents, flux loops, B-probes, and plasma current.
        """
        self.time_point = time_point

        self._build_interp_cache()

        pf = self._interp_group("pf", self.time_point)

        for i, coil in enumerate(self.pf_active.coil):
            if FlipIVF and "vf" in coil.name.lower():
                pf[..., i] *= -1

            if 'hdf' in coil.name.lower():
                pf[..., i] /= 5 # HDF coils has 5 turns. This division is validated with calibration coefficients of GBPT
                if FlipHDF:
                    pf[..., i] *= -1

        ip = self._interp_group("ip", self.time_point)
        # ip = self._correct_ip_hdf(pf, ip)

        self.snapshot = {
            "time": self.time_point,
            "time_ms": self.time_point * 1000,
            "FlipIVF": FlipIVF,
            "pf_currents": pf,
            "flux_loops": self._interp_group("flux", self.time_point),
            "voltage_loops": self._interp_group("volt", self.time_point),
            "b_tangential": self._interp_group("btan", self.time_point),
            "b_normal": self._interp_group("bnorm", self.time_point),
            "Ip": ip,
            "It": self._interp_cache["it"](self.time_point),
            "HCN": self._interp_group("hcn", self.time_point),
        }

        self.snapshot["Te_spitzer"] = self._cal_Te(self.snapshot)

        return self.snapshot

    def _add_snapshot(self, name, time, data):

        self._interp_cache[name] = []
        for t, d in zip(time, data):
            self._interp_cache[name].append(
                interp1d(
                    t, d, bounds_error=False, fill_value='extrapolate'
                )
            )

        self.snapshot[name] = self._interp_group(name, self.time_point)

        return self.snapshot

    def _cal_Te(self, snapshot, R = 0.65, a = 0.2, ln_lambda = 17):
        # Te_spitzer may be Nan due to negative VP in case of discontinuity
        constant = 1e-4 * R * ln_lambda / a**2
        return (constant * snapshot['Ip'][...,0] / snapshot['voltage_loops'][...,0])**(2/3)
    
    def get_inner_limiter_surface(self, R_center: float = 0.65, Z_center: float = 0.0):
        """
        Automatically extracts the continuous plasma-facing inner boundary 
        from the loaded limiter polygons using back-face culling.
        
        :param R_center: The estimated R coordinate of the plasma core (default 0.35m for TT-1).
        :param Z_center: The estimated Z coordinate of the plasma core (default 0.0m).
        :return: Tuple of (inner_R, inner_Z) ordered continuous NumPy arrays.
        """
        import numpy as np
        facing_R = []
        facing_Z = []
        
        for lim in self.wall.limiter:
            # Skip empty limiter blocks
            if len(lim.r) == 0 or len(lim.z) == 0:
                continue
                
            r_arr = np.copy(lim.r)
            z_arr = np.copy(lim.z)
            
            # 1. Ensure the polygon is perfectly closed
            if r_arr[0] != r_arr[-1] or z_arr[0] != z_arr[-1]:
                r_arr = np.append(r_arr, r_arr[0])
                z_arr = np.append(z_arr, z_arr[0])
                
            # 2. Determine Winding Order (Calculate Signed Area)
            area = 0.5 * np.sum(r_arr[:-1] * z_arr[1:] - r_arr[1:] * z_arr[:-1])
            if area < 0:
                # If Clockwise, reverse it to Counter-Clockwise (CCW) standard
                r_arr = r_arr[::-1]
                z_arr = z_arr[::-1]
                
            # 3. Evaluate every line segment in the polygon
            for i in range(len(r_arr) - 1):
                R1, Z1 = r_arr[i], z_arr[i]
                R2, Z2 = r_arr[i+1], z_arr[i+1]
                
                # Edge Vector
                dR = R2 - R1
                dZ = Z2 - Z1
                
                # Outward Normal Vector for CCW polygons
                N_R = dZ
                N_Z = -dR
                
                # Midpoint of the segment
                M_R = (R1 + R2) / 2.0
                M_Z = (Z1 + Z2) / 2.0
                
                # Vector pointing from segment to the Plasma Center
                V_R = R_center - M_R
                V_Z = Z_center - M_Z
                
                # The Dot Product Test
                dot_product = (N_R * V_R) + (N_Z * V_Z)
                
                # If positive, the segment is facing the plasma!
                if dot_product > 1e-5: 
                    facing_R.extend([R1, R2])
                    facing_Z.extend([Z1, Z2])

        # Safety check if no facing surfaces were detected
        if not facing_R:
            print("Warning: No plasma-facing limiter surfaces found.")
            return np.array([]), np.array([])

        # 4. Clean up duplicate corners and sort angularly into a continuous ring
        points = np.column_stack((facing_R, facing_Z))
        unique_points = np.unique(points, axis=0)
        
        # Calculate angle of each point relative to the plasma center
        angles = np.arctan2(unique_points[:, 1] - Z_center, unique_points[:, 0] - R_center)
        
        # Sort the points by angle to form a perfect, continuous 1D boundary line
        sort_idx = np.argsort(angles)
        
        return unique_points[sort_idx, 0], unique_points[sort_idx, 1]
    
    def print_coordinates(self) -> None:
        """
        Prints the coordinates of each coil and magnetic sensor positions.
        """
        print("--- PF Coils ---")
        for coil in self.pf_active.coil:
            for i, elem in enumerate(coil.element):
                print(f"Coil: {coil.name}, Element: {i} -> R: {elem.r:.4f}, Z: {elem.z:.4f}")

        print("\n--- Flux Loops ---")
        for fl in self.magnetics.flux_loop:
            for i, pos in enumerate(fl.position):
                print(f"Flux Loop: {fl.identifier}, Position: {i} -> R: {pos.r:.4f}, Z: {pos.z:.4f}")

        print("\n--- Poloidal Magnetic Probes (GBPT B-Probes) ---")
        for bp in self.magnetics.b_field_pol_probe:
            print(f"B-Probe: {bp.identifier} -> R: {bp.position.r:.4f}, Z: {bp.position.z:.4f}")

        print("\n--- Phi Magnetic Probes (GBPN B-Probes) ---")
        for bp in self.magnetics.b_field_tor_probe:
            print(f"B-Probe: {bp.identifier} -> R: {bp.position.r:.4f}, Z: {bp.position.z:.4f}")

    def plot_pf_coils(self, ax=None, show_legend=True):
        """Plots the PF coils (ohf coils as boxes with text labels, hdf coils as green lines with text labels).
        Args:
            ax (matplotlib.axes.Axes, optional): The axes to draw on. If None, creates a new figure.
            show_legend (bool): Whether to draw text labels for the ohf and hdf coils.
        Returns:
            matplotlib.axes.Axes: The axes object containing the plot.
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np

        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 8))
            is_standalone = True
        else:
            is_standalone = False

        # Plot Vessel
        for ves in self.wall.vessel:
            if len(ves.r) > 0 and len(ves.z) > 0:
                ax.plot(ves.r, ves.z, 'k-', linewidth=2)

        # Plot Limiters
        plot_lim_flag = False
        for lim in self.wall.limiter:
            if len(lim.r) > 0 and len(lim.z) > 0:
                ax.plot(
                    lim.r, lim.z, 'grey', linewidth=1,
                    label='limiter surface' if not plot_lim_flag else ''
                )
                plot_lim_flag = True

        # Center point and label radius for hdf coils, placed on a circumferential line
        center_r, center_z = 0.65, 0.00
        hdf_label_radius = 0.35  # larger than the ohf coil label offsets

        for i, coil in enumerate(self.pf_active.coil):
            if 'hdf' in coil.name:
                # Plot hdf coils as a single line through element centers
                R_coords = [elem.r for elem in coil.element]
                Z_coords = [elem.z for elem in coil.element]
                if R_coords and Z_coords:
                    ax.plot(R_coords, Z_coords, color='brown', linewidth=2)

                    # Label the coil on a circle of constant radius around (center_r, center_z),
                    # at the same angle as the coil's midpoint
                    if show_legend:
                        mid_idx = len(R_coords) // 2
                        r_mid = R_coords[mid_idx]
                        z_mid = Z_coords[mid_idx]

                        theta = np.arctan2(z_mid - center_z, r_mid - center_r)
                        r_label = center_r + hdf_label_radius * np.cos(theta)
                        z_label = center_z + hdf_label_radius * np.sin(theta)

                        ax.text(
                            r_label,
                            z_label,
                            coil.name.upper(),
                            fontsize=8,
                            va='center',
                            ha='center',
                            fontweight='bold'
                        )
                continue

            r_top_label = None
            z_top_label = None
            max_z_top = -float('inf')

            for elem in coil.element:
                r_center = elem.r
                z_center = elem.z
                width = elem.dr
                height = elem.dz

                r_lower_left = r_center - (width / 2)
                z_lower_left = z_center - (height / 2)

                rect_patch = patches.Rectangle(
                    (r_lower_left, z_lower_left),
                    width,
                    height,
                    linewidth=1,
                    edgecolor='brown',
                    facecolor='none',
                    alpha=0.6
                )
                ax.add_patch(rect_patch)

                # Track the topmost point across all elements of this coil
                elem_top = z_center + height / 2
                if elem_top > max_z_top:
                    max_z_top = elem_top
                    r_top_label = r_center
                    z_top_label = elem_top

            # Label the coil with text on top of its highest element
            if show_legend and r_top_label is not None:
                label = coil.name.upper()

                if label in ('VF1', 'OHF4'):
                    # Put these labels below the bottom of the coil
                    z_bottom_label = min(
                        elem.z - elem.dz / 2
                        for elem in coil.element
                    )

                    ax.text(
                        r_top_label + 0.025,
                        z_bottom_label - 0.02,
                        label,
                        fontsize=10,
                        va='top',
                        ha='center',
                        color='black',
                        fontweight='bold'
                    )
                else:
                    # Default: label above the coil
                    ax.text(
                        r_top_label + 0.025,
                        z_top_label + 0.01,
                        label,
                        fontsize=10,
                        va='bottom',
                        ha='center',
                        color='black',
                        fontweight='bold'
                    )

        ax.set_aspect('equal')

        if is_standalone:
            ax.set_xlabel('R [m]')
            ax.set_ylabel('Z [m]')
            ax.grid(True)
            plt.title('PF Coils')
            plt.tight_layout()
            plt.show()

        return ax
        
    def plot_diagnostics(self, ax=None, show_legend=True):
        """Plots the vessel wall, limiters, flux loops, and Mirnov probes.
        Args:
            ax (matplotlib.axes.Axes, optional): The axes to draw on. If None, creates a new figure.
            show_legend (bool): Whether to draw the legend and text labels for each diagnostic.
        Returns:
            matplotlib.axes.Axes: The axes object containing the plot.
        """
        import matplotlib.pyplot as plt
        import numpy as np

        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 8))
            is_standalone = True
        else:
            is_standalone = False

        # Center point for circumferential label placement
        center_r, center_z = 0.65, 0.00
        probe_label_radius = 0.28
        flux_label_radius = 0.32

        # Plot Vessel
        for ves in self.wall.vessel:
            if len(ves.r) > 0 and len(ves.z) > 0:
                ax.plot(ves.r, ves.z, 'k-', linewidth=2)

        # Plot B-probes (Mirnov probes)
        if self.magnetics.b_field_pol_probe:
            R_bprobe = [probe.position.r for probe in self.magnetics.b_field_pol_probe]
            Z_bprobe = [probe.position.z for probe in self.magnetics.b_field_pol_probe]
            ax.plot(R_bprobe, Z_bprobe, 'bs', markersize=4, label='Mirnov probes')


            # Add T (theta) and N (radial) direction arrows for the 3rd probe
            probe3 = self.magnetics.b_field_pol_probe[2]
            r3 = probe3.position.r
            z3 = probe3.position.z

            theta3 = np.arctan2(z3 - center_z, r3 - center_r)

            # Unit vectors: N is radial (points away from center), T is tangential (theta direction)
            n_hat = np.array([np.cos(theta3), np.sin(theta3)])
            t_hat = np.array([-np.sin(theta3), np.cos(theta3)])

            arrow_len = 0.06

            ax.annotate(
                '', xy=(r3 + arrow_len * n_hat[0], z3 + arrow_len * n_hat[1]),
                xytext=(r3, z3),
                arrowprops=dict(arrowstyle='->', color='blue', linewidth=1.5)
            )
            ax.text(
                r3 + (arrow_len + 0.015) * n_hat[0],
                z3 + (arrow_len + 0.015) * n_hat[1],
                'N', fontsize=8, color='blue', fontweight='bold',
                va='center', ha='center'
            )

            ax.annotate(
                '', xy=(r3 + arrow_len * t_hat[0], z3 + arrow_len * t_hat[1]),
                xytext=(r3, z3),
                arrowprops=dict(arrowstyle='->', color='blue', linewidth=1.5)
            )
            ax.text(
                r3 + (arrow_len + 0.015) * t_hat[0],
                z3 + (arrow_len + 0.015) * t_hat[1],
                'T', fontsize=8, color='blue', fontweight='bold',
                va='center', ha='center'
            )

            if show_legend:
                for probe in self.magnetics.b_field_pol_probe:
                    r_p = probe.position.r
                    z_p = probe.position.z

                    theta = np.arctan2(z_p - center_z, r_p - center_r)
                    r_label = center_r + probe_label_radius * np.cos(theta)
                    z_label = center_z + probe_label_radius * np.sin(theta)

                    ax.text(
                        r_label,
                        z_label,
                        probe.identifier.upper()[:-1],
                        fontsize=9,
                        va='center',
                        ha='center',
                        color='blue',
                        fontweight='bold'
                    )

        # Plot flux loops
        if self.magnetics.flux_loop:
            R_flux = []
            Z_flux = []
            for loop in self.magnetics.flux_loop:
                if 'FL' in loop.identifier and len(loop.position) > 0:
                    R_flux.append(loop.position[0].r)
                    Z_flux.append(loop.position[0].z)
            if R_flux:
                ax.plot(R_flux, Z_flux, 'ro', markersize=4, label='Flux loops')

            if show_legend:
                for loop in self.magnetics.flux_loop:
                    if 'FL' in loop.identifier and len(loop.position) > 0:
                        r_f = loop.position[0].r
                        z_f = loop.position[0].z

                        theta = np.arctan2(z_f - center_z, r_f - center_r)
                        r_label = center_r + flux_label_radius * np.cos(theta)
                        z_label = center_z + flux_label_radius * np.sin(theta)

                        ax.text(
                            r_label,
                            z_label,
                            loop.identifier,
                            fontsize=9,
                            va='center',
                            ha='center',
                            color='red',
                            fontweight='bold'
                        )

            # Plot HCN interferometer chords (hardcoded for now)
        hcn_chords = [
            {'identifier': 'HCN1', 'r1': 0.610, 'z1': 0.400, 'r2': 0.610, 'z2': -0.400},
            {'identifier': 'HCN2', 'r1': 0.650, 'z1': 0.400, 'r2': 0.650, 'z2': -0.400},
            {'identifier': 'HCN3', 'r1': 0.690, 'z1': 0.400, 'r2': 0.690, 'z2': -0.400},
        ]

        hcn_labeled = False
        for chord in hcn_chords:
            ax.plot(
                [chord['r1'], chord['r2']],
                [chord['z1'], chord['z2']],
                color='green', linewidth=1.5, linestyle='--',
                label='HCN interferometer' if not hcn_labeled else ''
            )
            hcn_labeled = True

            if show_legend:
                r_mid = (chord['r1'] + chord['r2']) / 2

                ax.text(
                    r_mid - 0.002,
                    0.0,
                    chord['identifier'],
                    fontsize=9,
                    va='bottom',
                    ha='center',
                    color='green',
                    fontweight='bold',
                    rotation=-45,
                    backgroundcolor='white',
                )

        # Plot Limiters
        plot_lim_flag = False
        for lim in self.wall.limiter:
            if len(lim.r) > 0 and len(lim.z) > 0:
                ax.plot(
                    lim.r, lim.z, 'grey', linewidth=1,
                    label='limiter surface' if not plot_lim_flag else ''
                )
                plot_lim_flag = True

        ax.set_aspect('equal')

        if is_standalone:
            ax.set_xlabel('R [m]')
            ax.set_ylabel('Z [m]')
            ax.grid(True)
            plt.title('Wall and Magnetic Sensors')
            plt.tight_layout()
            plt.show()

        return ax
    
    def plot_geometry(self, ax=None, show_legend=True):
        """Plots the vessel wall, limiters, PF coils, and magnetic sensors.
        Args:
            ax (matplotlib.axes.Axes, optional): The axes to draw on. If None, creates a new figure.
            show_legend (bool): Whether to draw legends and text labels for all plotted elements.
        Returns:
            matplotlib.axes.Axes: The axes object containing the plot.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 8))
            is_standalone = True
        else:
            is_standalone = False

        self.plot_diagnostics(ax=ax, show_legend=show_legend)
        self.plot_pf_coils(ax=ax, show_legend=show_legend)

        ax.set_aspect('equal')

        if is_standalone:
            ax.set_xlabel('R [m]')
            ax.set_ylabel('Z [m]')
            ax.grid(True)
            plt.title('Wall and Magnetic Sensors')
            plt.tight_layout()
            plt.show()

        return ax

    def get_discharge_time(self, discharge_current: float = 2000) -> tuple[float, float]:
        """
        Find the start and end times of the plasma discharge.

        The discharge start is defined as the first time the plasma current
        reaches or exceeds ``discharge_current`` when scanning from the
        beginning of the signal. The discharge end is defined as the last time
        the current is at or above ``discharge_current`` when scanning from
        the end of the signal.

        Parameters
        ----------
        discharge_current : float, optional
            Plasma current threshold (A) used to determine the discharge
            interval. Default is 2000 A.

        Returns
        -------
        tuple[float, float]
            A tuple ``(t_start, t_end)`` containing the discharge start and
            end times.

        Raises
        ------
        ValueError
            If the plasma current never reaches the specified threshold.
        """
        time = self.magnetics.ip[0].time
        ip = self.magnetics.ip[0].data

        above = ip >= discharge_current
        if not np.any(above):
            raise ValueError(
                f"Plasma current never reaches {discharge_current} A."
            )

        left_idx = np.argmax(above)
        right_idx = len(ip) - 1 - np.argmax(above[::-1])

        return time[left_idx], time[right_idx]

    def plot_signals(self, t_left_ms: float = None, t_right_ms: float = None,
                 zoom_time_ms: bool = False, show_plot=True):
        """Plots signals from flux loops, B-probes, plasma current, and PF coils."""
        
        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

        # --------------------------------------------------
        # 1. Plot Flux loops (F0 to F4)
        # --------------------------------------------------
        n_flux = min(5, len(self.magnetics.flux_loop))
        flux_colors = plt.get_cmap("tab10")(np.linspace(0, 1, n_flux))

        for i in range(n_flux):
            flux_loop = self.magnetics.flux_loop[i].measure
            if len(flux_loop.data) > 0:
                axes[0].plot(
                    flux_loop.time * 1000.0,
                    flux_loop.data,
                    color=flux_colors[i],
                    label=f'{self.magnetics.flux_loop[i].identifier} (Loop {i})'
                )

        if t_left_ms is not None and t_right_ms is not None and zoom_time_ms:
            axes[0].set_xlim(t_left_ms, t_right_ms)

        axes[0].set_ylabel('Flux [Wb]')
        axes[0].set_title('Flux Loops (F0 - F4)')
        axes[0].legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
        axes[0].grid(True)

        # --------------------------------------------------
        # 2. Plot B-field Poloidal Probes (GBP1T to GBP12T)
        # --------------------------------------------------
        n_bprobe = min(12, len(self.magnetics.b_field_pol_probe))
        bprobe_colors = plt.get_cmap("tab20")(np.linspace(0, 1, n_bprobe))

        for i in range(n_bprobe):
            probe = self.magnetics.b_field_pol_probe[i].measure
            if len(probe.data) > 0:
                axes[1].plot(
                    probe.time * 1000.0,
                    probe.data,
                    color=bprobe_colors[i],
                    label=self.magnetics.b_field_pol_probe[i].identifier
                )

        if t_left_ms is not None and t_right_ms is not None and zoom_time_ms:
            axes[1].set_xlim(t_left_ms, t_right_ms)

        axes[1].set_ylabel('Magnetic Field [T]')
        axes[1].set_title('Poloidal B-field Probes')
        axes[1].legend(loc='upper left', bbox_to_anchor=(1, 1),
                    frameon=False, ncols=2)
        axes[1].grid(True)

        # --------------------------------------------------
        # 3. Plot B-field Phi Probes (GBP1N to GBP12N)
        # --------------------------------------------------
        n_bprobe = min(12, len(self.magnetics.b_field_tor_probe))
        bprobe_colors = plt.get_cmap("tab20")(np.linspace(0, 1, n_bprobe))

        for i in range(n_bprobe):
            probe = self.magnetics.b_field_tor_probe[i].measure
            if len(probe.data) > 0:
                axes[2].plot(
                    probe.time * 1000.0,
                    probe.data,
                    color=bprobe_colors[i],
                    label=self.magnetics.b_field_tor_probe[i].identifier
                )

        if t_left_ms is not None and t_right_ms is not None and zoom_time_ms:
            axes[2].set_xlim(t_left_ms, t_right_ms)

        axes[2].set_ylabel('Magnetic Field [T]')
        axes[2].set_title('Toroidal B-field Probes')
        axes[2].legend(loc='upper left', bbox_to_anchor=(1, 1),
                    frameon=False, ncols=2)
        axes[2].grid(True)

        # --------------------------------------------------
        # 4. Plot Plasma Current (IP1 and IP2)
        # --------------------------------------------------
        n_ip = len(self.magnetics.ip)
        ip_colors = plt.get_cmap("tab10")(np.linspace(0, 1, n_ip))

        for i, ip_data in enumerate(self.magnetics.ip):
            if len(ip_data.data) > 0:
                axes[3].plot(
                    ip_data.time * 1000.0,
                    ip_data.data,
                    color=ip_colors[i],
                    label=f'IP{i+1}'
                )

        if t_left_ms is not None and t_right_ms is not None and zoom_time_ms:
            axes[3].set_xlim(t_left_ms, t_right_ms)

        if t_left_ms is not None and t_right_ms is not None:
            axes[3].axvline(x=t_left_ms, color='grey', linestyle='-',
                            label='t_left')
            axes[3].axvline(x=t_right_ms, color='grey', linestyle='-',
                            label='t_right')

        axes[3].set_ylabel('Current [A]')
        axes[3].set_title('Plasma Current (IP)')
        axes[3].legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
        axes[3].grid(True)

        # --------------------------------------------------
        # 5. Plot PF Coils Current and TF Current
        # --------------------------------------------------
        n_pf = len(self.pf_active.coil) + (1 if len(self.tf.data) > 0 else 0)
        pf_colors = plt.get_cmap("tab20")(np.linspace(0, 1, n_pf))

        # PF Coils
        color_idx = 0
        for coil in self.pf_active.coil:
            if len(coil.current.data) > 0:
                axes[4].plot(
                    coil.current.time * 1000.0,
                    coil.current.data,
                    color=pf_colors[color_idx],
                    label=coil.name
                )
                color_idx += 1

        # TF Current
        if len(self.tf.data) > 0:
            axes[4].plot(
                self.tf.time * 1000.0,
                self.tf.data,
                color=pf_colors[color_idx],
                label="It"
            )

        if t_left_ms is not None and t_right_ms is not None:
            axes[4].axvline(x=t_left_ms, color='grey', linestyle='-',
                            label='t_left')
            axes[4].axvline(x=t_right_ms, color='grey', linestyle='-',
                            label='t_right')

        axes[4].set_xlabel('Time [ms]')
        axes[4].set_ylabel('Current [A]')
        axes[4].set_title('PF Coils Current')
        axes[4].legend(loc='upper left', bbox_to_anchor=(1, 1),
                    frameon=False, ncols=2)
        axes[4].grid(True)

        fig.suptitle(f'TT-1 Shot {self.shot} Run {self.run} Signals')

        plt.tight_layout()

        if show_plot:
            plt.show()

    def plot_active_coils(self, t_left_ms:float = None, t_right_ms:float = None, show_plot = False):
        fig, axes = plt.subplots(nrows=4, ncols=1, sharex=True, figsize=(10,12))

        name_axis_map = {"vf":0, "ohf":1,"hdf":2,"It":3}

        # plotting values
        for coil in self.pf_active.coil:
            # get coil name
            coil_name = str(coil.name)

            # get axis to plot
            coil_type = ''.join(char for char in coil_name if char.isalpha())
            ax = axes[name_axis_map[coil_type]]

            ax.plot(coil.current.time * 1000.0, coil.current.data, label=coil_name)
        
        axes[-1].plot(self.tf.time*1000.0, self.tf.data, label="tf")

        # set labels and limits lines
        for ax, title in zip(axes, ("vf", "ohf", "hdf", "tf")):
            ax.set_ylabel("Electric current [A]")
            ax.legend(loc='lower left', ncols=2)
            ax.set_title(title)

            if t_left_ms is not None and t_right_ms is not None:
                ax.axvline(x=t_left_ms, color='grey', linestyle='--')
                ax.axvline(x=t_right_ms, color='grey', linestyle='--')
        
        fig.suptitle(f"Active coils of shot {self.shot}")
        axes[-1].set_xlabel("time [ms]")
        plt.tight_layout()

        if show_plot: plt.show()
        return fig


if __name__ == '__main__':
    from matplotlib import pyplot as plt
    for shot_num in [1641]:
        tt1 = TT1Machine(shot=shot_num, run=1003)
        tt1.load_discharge()

        snapshot = tt1.get_snapshot(0.360)
        print(snapshot['Te_spitzer'])