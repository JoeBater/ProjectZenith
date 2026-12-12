import numpy as np
import pytest

from src.geometry import (EARTH_RADIUS_KM, central_angle, destination_point, elevation_angle,
                          great_circle_distance, horizon_central_angle, is_visible,
                          off_boresight_angle, slant_range)

R = EARTH_RADIUS_KM
H = 1200.0


class TestGreatCircle:
    def test_same_point_is_zero(self):
        assert great_circle_distance(51.5, -0.1, 51.5, -0.1) == pytest.approx(0.0, abs=1e-9)

    def test_quarter_equator(self):
        assert great_circle_distance(0, 0, 0, 90) == pytest.approx(np.pi * R / 2)

    def test_pole_to_equator(self):
        assert great_circle_distance(90, 0, 0, 123) == pytest.approx(np.pi * R / 2)

    def test_antipodes(self):
        assert central_angle(10, 20, -10, -160) == pytest.approx(np.pi)

    def test_dateline_wrap(self):
        assert central_angle(0, 179.5, 0, -179.5) == pytest.approx(np.radians(1.0))

    def test_symmetric_and_vectorised(self):
        lat = np.array([0.0, 30.0, -45.0])
        lon = np.array([0.0, 60.0, 170.0])
        a = central_angle(lat, lon, 12.0, -7.0)
        b = central_angle(12.0, -7.0, lat, lon)
        np.testing.assert_allclose(a, b)
        assert a.shape == (3,)

    def test_destination_point_round_trip(self):
        psi = np.radians(7.3)
        for bearing in (0, 45, 133, 270):
            lat, lon = destination_point(40.0, -100.0, bearing, psi)
            assert central_angle(40.0, -100.0, lat, lon) == pytest.approx(psi)


class TestSlantRange:
    def test_nadir_equals_altitude(self):
        assert slant_range(0.0, H) == pytest.approx(H)

    def test_horizon_is_tangent(self):
        psi_h = horizon_central_angle(H)
        expected = np.sqrt((R + H) ** 2 - R ** 2)
        assert slant_range(psi_h, H) == pytest.approx(expected)

    def test_increases_with_central_angle(self):
        psi = np.linspace(0, np.pi, 50)
        assert np.all(np.diff(slant_range(psi, H)) > 0)

    def test_matches_cartesian(self):
        psi = 0.3
        sat = np.array([0.0, R + H])
        rx = R * np.array([np.sin(psi), np.cos(psi)])
        assert slant_range(psi, H) == pytest.approx(np.linalg.norm(sat - rx))


class TestAngles:
    def test_off_boresight_zero_at_nadir(self):
        assert off_boresight_angle(0.0, H) == 0.0

    def test_elevation_90_at_nadir(self):
        assert elevation_angle(0.0, H) == pytest.approx(np.pi / 2)

    def test_elevation_zero_at_horizon(self):
        assert elevation_angle(horizon_central_angle(H), H) == pytest.approx(0.0, abs=1e-12)

    def test_off_boresight_at_horizon_is_earth_limb(self):
        assert off_boresight_angle(horizon_central_angle(H), H) == pytest.approx(np.arcsin(R / (R + H)))

    def test_angle_sum_identity(self):
        psi = np.linspace(0.0, horizon_central_angle(H), 100)
        total = off_boresight_angle(psi, H) + elevation_angle(psi, H) + psi
        np.testing.assert_allclose(total, np.pi / 2, atol=1e-12)

    def test_off_boresight_sine_rule(self):
        psi = np.linspace(0.01, 0.5, 20)
        d = slant_range(psi, H)
        np.testing.assert_allclose(np.sin(off_boresight_angle(psi, H)), R * np.sin(psi) / d)


class TestVisibility:
    def test_nadir_visible(self):
        assert is_visible(0.0, H)

    def test_just_inside_and_outside_horizon(self):
        psi_h = horizon_central_angle(H)
        assert is_visible(psi_h * (1 - 1e-6), H)
        assert not is_visible(psi_h * (1 + 1e-6), H)

    def test_matches_elevation_sign(self):
        psi = np.linspace(0, np.pi, 1001)
        np.testing.assert_array_equal(is_visible(psi, H), elevation_angle(psi, H) >= -1e-12)

    def test_far_side_not_visible(self):
        assert not is_visible(np.pi, H)
