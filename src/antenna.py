"""Rotationally symmetric transmit antenna patterns.

A pattern maps off-boresight angle theta (rad) to relative power gain G(theta),
normalised so G(0) = 1. Any subclass of AntennaPattern can be attached to a
Satellite.
"""
from abc import ABC, abstractmethod

import numpy as np


class AntennaPattern(ABC):
    @abstractmethod
    def gain(self, theta):
        """Relative power gain for off-boresight angle(s) theta in radians."""

    def __call__(self, theta):
        return self.gain(theta)


class HardConeAntenna(AntennaPattern):
    """Idealised beam: G = 1 for theta <= half-power angle, 0 outside."""

    def __init__(self, half_power_angle_deg):
        if half_power_angle_deg <= 0:
            raise ValueError("half_power_angle_deg must be positive")
        self.half_power_angle_deg = float(half_power_angle_deg)
        self._half_power_angle = np.radians(self.half_power_angle_deg)

    def gain(self, theta):
        return np.where(np.abs(theta) <= self._half_power_angle, 1.0, 0.0)

    def __repr__(self):
        return f"HardConeAntenna(half_power_angle_deg={self.half_power_angle_deg})"


class GaussianAntenna(AntennaPattern):
    """Gaussian main lobe: G = 2^-(theta/theta_hp)^2, so G(theta_hp) = 0.5.

    G is positive for every theta (until it underflows double precision, around
    theta > 32 * theta_hp), so receivers outside the nominal beam keep some power.
    """

    def __init__(self, half_power_angle_deg):
        if half_power_angle_deg <= 0:
            raise ValueError("half_power_angle_deg must be positive")
        self.half_power_angle_deg = float(half_power_angle_deg)
        self._half_power_angle = np.radians(self.half_power_angle_deg)

    def gain(self, theta):
        x = np.asarray(theta) / self._half_power_angle
        return np.exp2(-(x * x))

    def __repr__(self):
        return f"GaussianAntenna(half_power_angle_deg={self.half_power_angle_deg})"
