import numpy as np

from src.antenna import AntennaPattern, GaussianAntenna
from src.position import Position

DEFAULT_ALTITUDE_KM = 1200.0
DEFAULT_HALF_POWER_ANGLE_DEG = 5.0


class Satellite:
    """A static satellite with one nadir-pointing beam.

    position is (longitude_deg, latitude_deg, altitude_m) of the satellite, so
    (position.x, position.y) is its subsatellite point.
    """

    def __init__(self, name, orbit_altitude=DEFAULT_ALTITUDE_KM, latitude=0.0, longitude=0.0,
                 antenna: AntennaPattern = None, reference_power=1.0):
        if orbit_altitude <= 0:
            raise ValueError("orbit_altitude must be positive (km)")
        self.name = name
        self.orbit_altitude = float(orbit_altitude)  # km
        self.position = Position(float(longitude), float(latitude), self.orbit_altitude * 1000)
        self.antenna = antenna if antenna is not None else GaussianAntenna(DEFAULT_HALF_POWER_ANGLE_DEG)
        self.reference_power = float(reference_power)  # received power at nadir (P_nadir)

    @property
    def latitude(self):
        return self.position.y

    @property
    def longitude(self):
        return self.position.x

    def get_info(self):
        return (f"Satellite Name: {self.name}, Orbit Altitude: {self.orbit_altitude} km, "
                f"Subsatellite point: ({self.latitude:.3f}, {self.longitude:.3f}), "
                f"Antenna: {self.antenna!r}")


def shell_constellation(count, orbit_altitude=DEFAULT_ALTITUDE_KM, antenna_factory=None,
                        reference_power=1.0, name_prefix="SAT"):
    """Place ``count`` static satellites spread evenly over a spherical shell.

    Subsatellite points follow a Fibonacci lattice. ``antenna_factory`` is a
    zero-argument callable returning an AntennaPattern (default: Gaussian, 5 deg).
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if antenna_factory is None:
        antenna_factory = lambda: GaussianAntenna(DEFAULT_HALF_POWER_ANGLE_DEG)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    i = np.arange(count)
    z = 1.0 - 2.0 * (i + 0.5) / count
    lats = np.degrees(np.arcsin(z))
    lons = (np.degrees(golden_angle * i) + 180.0) % 360.0 - 180.0
    return [Satellite(f"{name_prefix}-{k:03d}", orbit_altitude, lat, lon,
                      antenna=antenna_factory(), reference_power=reference_power)
            for k, (lat, lon) in enumerate(zip(lats, lons))]
