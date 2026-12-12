import numpy as np
import pytest

from src.antenna import GaussianAntenna, HardConeAntenna
from src.geometry import (central_angle, destination_point, horizon_central_angle,
                          off_boresight_angle, slant_range)
from src.grid import Grid
from src.propagation import (grid_received_power_matrix, inverse_square_attenuation,
                             received_power, received_power_matrix, total_received_power)
from src.satellite import Satellite, shell_constellation

H = 1200.0


def make_sat(lat=10.0, lon=20.0, antenna=None, p=1.0, alt=H):
    return Satellite("T", alt, lat, lon, antenna=antenna or GaussianAntenna(5.0), reference_power=p)


class TestInverseSquare:
    def test_unity_at_altitude(self):
        assert inverse_square_attenuation(H, H) == 1.0

    @pytest.mark.parametrize("k", [2.0, 3.0, 10.0])
    def test_follows_inverse_square(self, k):
        assert inverse_square_attenuation(H, k * H) == pytest.approx(1 / k ** 2)

    def test_received_power_scales_with_distance(self):
        # wide hard cone -> G = 1, so P/P_nadir must be exactly (h/d)^2
        sat = make_sat(antenna=HardConeAntenna(60.0))
        psi = np.radians([0.0, 2.0, 5.0, 10.0])
        lat, lon = destination_point(sat.latitude, sat.longitude, 30.0, psi)
        p = received_power(sat, lat, lon)
        np.testing.assert_allclose(p, (H / slant_range(psi, H)) ** 2, rtol=1e-9)


class TestNadir:
    @pytest.mark.parametrize("p_nadir", [1.0, 3.5e-12])
    @pytest.mark.parametrize("antenna", [GaussianAntenna(5.0), HardConeAntenna(5.0)])
    def test_reference_power_at_nadir(self, p_nadir, antenna):
        sat = make_sat(lat=-33.0, lon=151.0, antenna=antenna, p=p_nadir)
        assert received_power(sat, -33.0, 151.0) == pytest.approx(p_nadir, rel=1e-12)

    def test_off_boresight_and_slant_at_nadir(self):
        sat = make_sat()
        psi = central_angle(sat.latitude, sat.longitude, sat.latitude, sat.longitude)
        assert slant_range(psi, sat.orbit_altitude) == pytest.approx(H)
        assert off_boresight_angle(psi, sat.orbit_altitude) == pytest.approx(0.0, abs=1e-12)


class TestBeamAndHorizon:
    def test_gaussian_half_power_includes_spreading(self):
        sat = make_sat()
        # find psi where theta = half-power angle: R sin psi / d = sin(theta)
        psis = np.linspace(0, 0.05, 200001)
        idx = np.argmin(np.abs(off_boresight_angle(psis, H) - np.radians(5.0)))
        psi = psis[idx]
        lat, lon = destination_point(sat.latitude, sat.longitude, 0.0, psi)
        expected = 0.5 * (H / slant_range(psi, H)) ** 2
        assert received_power(sat, lat, lon) == pytest.approx(expected, rel=1e-4)

    def test_outside_gaussian_beam_nonzero_with_los(self):
        sat = make_sat()
        psi = np.linspace(np.radians(3.0), horizon_central_angle(H) * 0.999, 50)
        lat, lon = destination_point(sat.latitude, sat.longitude, 77.0, psi)
        p = received_power(sat, lat, lon)
        assert np.all(off_boresight_angle(psi, H)[5:] > np.radians(5.0))
        assert np.all(p > 0)

    def test_below_horizon_zero(self):
        sat = make_sat()
        psi = np.linspace(horizon_central_angle(H) * 1.001, np.pi, 50)
        lat, lon = destination_point(sat.latitude, sat.longitude, 200.0, psi)
        np.testing.assert_array_equal(received_power(sat, lat, lon), 0.0)

    def test_hard_cone_zero_outside_beam(self):
        sat = make_sat(antenna=HardConeAntenna(5.0))
        lat, lon = destination_point(sat.latitude, sat.longitude, 0.0, np.radians(2.0))
        assert received_power(sat, lat, lon) == 0.0


class TestSymmetry:
    @pytest.mark.parametrize("psi_deg", [0.3, 1.0, 5.0, 20.0, 32.0])
    def test_rotationally_symmetric_about_subsatellite_point(self, psi_deg):
        sat = make_sat(lat=52.0, lon=-3.0)
        bearings = np.arange(0.0, 360.0, 15.0)
        lat, lon = destination_point(sat.latitude, sat.longitude, bearings, np.radians(psi_deg))
        p = received_power(sat, lat, lon)
        np.testing.assert_allclose(p, p[0], rtol=1e-9, atol=1e-300)

    def test_identical_satellites_same_profile(self):
        a = make_sat(lat=0.0, lon=0.0)
        b = make_sat(lat=-60.0, lon=120.0)
        psi = np.radians(np.linspace(0, 30, 31))
        la, oa = destination_point(a.latitude, a.longitude, 10.0, psi)
        lb, ob = destination_point(b.latitude, b.longitude, 250.0, psi)
        np.testing.assert_allclose(received_power(a, la, oa), received_power(b, lb, ob), rtol=1e-9)


class TestMatrix:
    def test_shape_and_columns(self):
        sats = shell_constellation(4)
        grid = Grid(36, 18)
        m = grid_received_power_matrix(grid, sats, chunk_size=100)
        assert m.shape == (grid.num_cells, 4)
        lat, lon = grid.receiver_coordinates()
        for j, s in enumerate(sats):
            np.testing.assert_allclose(m[:, j], received_power(s, lat, lon))

    def test_chunking_does_not_change_result(self):
        sats = shell_constellation(3)
        lat, lon = Grid(50, 40).receiver_coordinates()
        np.testing.assert_array_equal(received_power_matrix(sats, lat, lon, chunk_size=7),
                                      received_power_matrix(sats, lat, lon))

    def test_total_is_sum_over_satellites(self):
        sats = shell_constellation(5)
        lat, lon = Grid(20, 10).receiver_coordinates()
        m = received_power_matrix(sats, lat, lon)
        np.testing.assert_allclose(total_received_power(m), m.sum(axis=1))

    def test_grid_receiver_index_matches_cell(self):
        grid = Grid(30, 20, lat_range=(-10, 10), lon_range=(0, 30))
        sat = make_sat(lat=0.0, lon=15.0)
        m = grid_received_power_matrix(grid, [sat])
        cell = grid.get_cell(7, 13)
        expected = received_power(sat, cell.position.y, cell.position.x)
        assert m[grid.receiver_index(7, 13), 0] == pytest.approx(expected)

    def test_float32_option(self):
        lat, lon = Grid(10, 10).receiver_coordinates()
        assert received_power_matrix(shell_constellation(2), lat, lon, dtype=np.float32).dtype == np.float32

    def test_mismatched_inputs_rejected(self):
        with pytest.raises(ValueError):
            received_power_matrix([make_sat()], [0.0, 1.0], [0.0])
