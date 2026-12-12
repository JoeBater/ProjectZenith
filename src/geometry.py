"""Spherical-Earth geometry between a satellite and ground receivers.

All functions are vectorised over NumPy arrays. Angles in the public API are
radians unless the name says ``_deg``; distances are km.

Geometry (Earth centre O, receiver R on the surface, satellite S at altitude h
above its subsatellite point):

    psi       central angle between R and the subsatellite point
    d         slant range |RS| = sqrt(Re^2 + (Re+h)^2 - 2 Re (Re+h) cos psi)
    theta     off-boresight angle at S (boresight = nadir, towards O)
              = atan2(Re sin psi, (Re+h) - Re cos psi)
    epsilon   elevation of S above R's local horizon
              = atan2((Re+h) cos psi - Re, (Re+h) sin psi)

These satisfy theta + epsilon + psi = 90 deg. S is above R's geometric horizon
iff epsilon >= 0, i.e. cos psi >= Re / (Re + h).
"""
import numpy as np

EARTH_RADIUS_KM = 6371.0


def central_angle(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Great-circle central angle (rad) between points, via the haversine formula."""
    lat1 = np.radians(lat1_deg)
    lat2 = np.radians(lat2_deg)
    dlat = lat2 - lat1
    dlon = np.radians(np.asarray(lon2_deg) - np.asarray(lon1_deg))
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def great_circle_distance(lat1_deg, lon1_deg, lat2_deg, lon2_deg, radius=EARTH_RADIUS_KM):
    """Great-circle surface distance (km)."""
    return radius * central_angle(lat1_deg, lon1_deg, lat2_deg, lon2_deg)


def slant_range(psi, altitude, radius=EARTH_RADIUS_KM):
    """Straight-line satellite-to-receiver distance (km) for central angle psi."""
    r_sat = radius + altitude
    d2 = radius ** 2 + r_sat ** 2 - 2.0 * radius * r_sat * np.cos(psi)
    return np.sqrt(np.maximum(d2, 0.0))


def off_boresight_angle(psi, altitude, radius=EARTH_RADIUS_KM):
    """Angle (rad) at the satellite between nadir and the receiver direction."""
    r_sat = radius + altitude
    return np.arctan2(radius * np.sin(psi), r_sat - radius * np.cos(psi))


def elevation_angle(psi, altitude, radius=EARTH_RADIUS_KM):
    """Elevation (rad) of the satellite above the receiver's local horizon."""
    r_sat = radius + altitude
    return np.arctan2(r_sat * np.cos(psi) - radius, r_sat * np.sin(psi))


def horizon_central_angle(altitude, radius=EARTH_RADIUS_KM):
    """Largest central angle (rad) at which the satellite is still on/above the horizon."""
    return np.arccos(radius / (radius + altitude))


def is_visible(psi, altitude, radius=EARTH_RADIUS_KM):
    """True where the Earth does not obstruct the link (elevation >= 0)."""
    return np.cos(psi) >= radius / (radius + altitude)


def destination_point(lat_deg, lon_deg, bearing_deg, psi):
    """Point reached by travelling central angle psi (rad) from (lat, lon) on a bearing."""
    lat1 = np.radians(lat_deg)
    lon1 = np.radians(lon_deg)
    brg = np.radians(bearing_deg)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(psi) + np.cos(lat1) * np.sin(psi) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(psi) * np.cos(lat1),
                             np.cos(psi) - np.sin(lat1) * np.sin(lat2))
    lon2_deg = (np.degrees(lon2) + 180.0) % 360.0 - 180.0
    return np.degrees(lat2), lon2_deg
