import numpy as np
import pytest

from src.antenna import AntennaPattern, GaussianAntenna, HardConeAntenna

HP = 5.0


@pytest.mark.parametrize("cls", [GaussianAntenna, HardConeAntenna])
def test_unit_gain_on_boresight(cls):
    assert cls(HP).gain(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("cls", [GaussianAntenna, HardConeAntenna])
def test_rejects_non_positive_angle(cls):
    with pytest.raises(ValueError):
        cls(0.0)


@pytest.mark.parametrize("cls", [GaussianAntenna, HardConeAntenna])
def test_is_interchangeable_pattern(cls):
    ant = cls(HP)
    assert isinstance(ant, AntennaPattern)
    theta = np.radians([0.0, 2.0, 4.0])
    np.testing.assert_array_equal(ant(theta), ant.gain(theta))


def test_gaussian_half_power_point():
    assert GaussianAntenna(HP).gain(np.radians(HP)) == pytest.approx(0.5)


def test_gaussian_nonzero_outside_beam():
    theta = np.radians([2 * HP, 5 * HP, 57.0])  # 57 deg ~ Earth limb from 1200 km
    g = GaussianAntenna(HP).gain(theta)
    assert np.all(g > 0)
    assert np.all(np.diff(g) < 0)


def test_gaussian_symmetric():
    ant = GaussianAntenna(HP)
    assert ant.gain(np.radians(3.0)) == ant.gain(np.radians(-3.0))


def test_hard_cone():
    ant = HardConeAntenna(HP)
    g = ant.gain(np.radians([0.0, 4.999, 5.0, 5.001, 30.0]))
    np.testing.assert_array_equal(g, [1, 1, 1, 0, 0])
