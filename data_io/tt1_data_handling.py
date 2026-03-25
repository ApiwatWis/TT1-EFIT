# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 10:00:00 2026

@author: apiwat
"""

import numpy as np
from dataclasses import dataclass, field
from scipy.interpolate import interp1d
import imas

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
class BProbe:
    """IMAS-compliant data structure for a single magnetic probe."""
    identifier: str
    position: SensorGeometry
    measure: SensorData

@dataclass
class MagneticsIDS:
    """IMAS-compliant data structure for magnetics data."""
    flux_loop: list[FluxLoop] = field(default_factory=list)
    b_field_pol_probe: list[BProbe] = field(default_factory=list)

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
class WallIDS:
    """IMAS-compliant data structure for the vacuum vessel wall."""
    r: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))

# -------------------------------------------------------------------------------------------------
# --- Main Class for TT-1 Data Handling ---
# -------------------------------------------------------------------------------------------------

class TT1Machine:
    """
    A class to handle TT-1 data, including loading from IMAS and providing snapshots.
    """
    def __init__(self, shot: int, run: int = 1001):
        """
        Initializes the TT1Machine with empty data structures and database info.
        
        :param shot: The shot number.
        :param run: The run number, defaults to 1001.
        """
        self.shot = shot
        self.run = run
        self.pf_active = PFActiveIDS()
        self.magnetics = MagneticsIDS()
        self.wall = WallIDS()
        self.user = 'apiwat'
        self.machine = 'tt1'

    def load_discharge(self):
        """
        Loads discharge data from the IMAS database.
        """
        try:
            db_entry = imas.DBEntry(imas.ids_defs.HDF5_BACKEND, self.machine, self.shot, self.run, user_name=self.user)
            status = db_entry.open()
            if isinstance(status, (list, tuple)) and status[0] != 0:
                raise ConnectionError(f"Failed to connect to the IMAS database. Status: {status}")

            # Fetch PF active coils data
            pf_active_ids = db_entry.get('pf_active')
            for coil_data in pf_active_ids.coil:
                elements = [
                    CoilElement(
                        r=elem.geometry.rectangle.r, 
                        z=elem.geometry.rectangle.z, 
                        dr=elem.geometry.rectangle.width, 
                        dz=elem.geometry.rectangle.height,
                        area=elem.geometry.rectangle.width * elem.geometry.rectangle.height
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

            # Fetch magnetics data
            magnetics_ids = db_entry.get('magnetics')
            for i, fl_data in enumerate(magnetics_ids.flux_loop):
                positions = [SensorGeometry(r=pos.r, z=pos.z) for pos in fl_data.position]
                flux_loop = FluxLoop(
                    identifier=getattr(fl_data, 'name', f"F{i}"),
                    position=positions,
                    measure=SensorData(
                        time=fl_data.flux.time, 
                        data=fl_data.flux.data 
                    )
                )
                self.magnetics.flux_loop.append(flux_loop)

            for i, bp_data in enumerate(magnetics_ids.b_field_pol_probe):
                b_probe = BProbe(
                    identifier=getattr(bp_data, 'name', f"GBP{i+1}T"),
                    position=SensorGeometry(
                        r=bp_data.position.r,
                        z=bp_data.position.z
                        # angle_pol=bp_data.position.angle_pol # TODO: Add angle_pol and angle_tor if available in the data structure
                    ),
                    measure=SensorData(
                        time=bp_data.field.time,
                        data=bp_data.field.data
                    )
                )
                self.magnetics.b_field_pol_probe.append(b_probe)

            db_entry.close()

        except Exception as e:
            print(f"An error occurred while loading discharge data: {e}")

    def get_snapshot(self, time_point: float) -> dict:
        """
        Interpolates the data at a specific time point.
        
        :param time_point: The time in seconds to interpolate the data at.
        :return: A dictionary with interpolated values for PF currents, flux loops, and B-probes.
        """
        snapshot = {
            'pf_currents': [],
            'flux_loops': [],
            'b_probes': []
        }

        # Interpolate PF coil currents
        for coil in self.pf_active.coil:
            if coil.current.time.size > 0:
                f = interp1d(coil.current.time, coil.current.data, bounds_error=False, fill_value="extrapolate")
                snapshot['pf_currents'].append(f(time_point))

        # Interpolate flux loop data
        for fl in self.magnetics.flux_loop:
            if fl.measure.time.size > 0:
                f = interp1d(fl.measure.time, fl.measure.data, bounds_error=False, fill_value="extrapolate")
                snapshot['flux_loops'].append(f(time_point))

        # Interpolate B-probe data
        for bp in self.magnetics.b_field_pol_probe:
            if bp.measure.time.size > 0:
                f = interp1d(bp.measure.time, bp.measure.data, bounds_error=False, fill_value="extrapolate")
                snapshot['b_probes'].append(f(time_point))

        return snapshot

if __name__ == '__main__':
    # Example usage:
    shot_num = 1641  # Replace with a real shot number
    tt1 = TT1Machine(shot=shot_num)
    tt1.load_discharge()
    
    time_to_interpolate = 0.35  # Replace with a time of interest
    interpolated_data = tt1.get_snapshot(time_to_interpolate)
    
    print(f"Interpolated data at t={time_to_interpolate}s:")
    print("PF Currents:", interpolated_data['pf_currents'])
    print("Flux Loops:", interpolated_data['flux_loops'])
    print("B-Probes:", interpolated_data['b_probes'])
