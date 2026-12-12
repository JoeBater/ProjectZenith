"""Free-space received-power model.

For a visible link:  P_rx = P_nadir * (h / d)^2 * G(theta)
and P_rx = 0 when the satellite is below the receiver's geometric horizon.
Receivers have omnidirectional antennas; there is no atmospheric loss.
"""
import numpy as np

from src.geometry import (EARTH_RADIUS_KM, central_angle, is_visible, off_boresight_angle,
                          slant_range)

DEFAULT_CHUNK_SIZE = 250_000


def inverse_square_attenuation(altitude, distance):
    """(h / d)^2: free-space power relative to the nadir distance h."""
    return (np.asarray(altitude, dtype=float) / np.asarray(distance, dtype=float)) ** 2


def received_power(satellite, rx_lat_deg, rx_lon_deg, radius=EARTH_RADIUS_KM):
    """Received power at the given receivers from one satellite (float64 array)."""
    h = satellite.orbit_altitude
    psi = central_angle(rx_lat_deg, rx_lon_deg, satellite.latitude, satellite.longitude)
    d = slant_range(psi, h, radius)
    theta = off_boresight_angle(psi, h, radius)
    power = satellite.reference_power * inverse_square_attenuation(h, d) * satellite.antenna.gain(theta)
    return np.where(is_visible(psi, h, radius), power, 0.0)


def received_power_matrix(satellites, rx_lat_deg, rx_lon_deg, radius=EARTH_RADIUS_KM,
                          dtype=np.float64, chunk_size=DEFAULT_CHUNK_SIZE):
    """Received power matrix of shape (num_receivers, num_satellites).

    Entry [i, j] is the power at receiver i from satellite j. Receivers are
    processed in chunks of ``chunk_size`` to bound temporary memory.
    float32 halves the result's memory but underflows to 0 for very weak
    far-sidelobe values (below ~1e-45).
    """
    rx_lat_deg = np.asarray(rx_lat_deg, dtype=float).ravel()
    rx_lon_deg = np.asarray(rx_lon_deg, dtype=float).ravel()
    if rx_lat_deg.shape != rx_lon_deg.shape:
        raise ValueError("receiver latitude and longitude arrays must have the same length")
    n_rx = rx_lat_deg.size
    out = np.empty((n_rx, len(satellites)), dtype=dtype)
    for start in range(0, n_rx, chunk_size):
        stop = min(start + chunk_size, n_rx)
        lat = rx_lat_deg[start:stop]
        lon = rx_lon_deg[start:stop]
        for j, sat in enumerate(satellites):
            out[start:stop, j] = received_power(sat, lat, lon, radius)
    return out


def grid_received_power_matrix(grid, satellites, **kwargs):
    """received_power_matrix for every cell of a Grid (row index = y * width + x)."""
    lat, lon = grid.receiver_coordinates()
    return received_power_matrix(satellites, lat, lon, **kwargs)


def total_received_power(power_matrix):
    """Combined power at each receiver summed over all satellites."""
    return power_matrix.sum(axis=1)
