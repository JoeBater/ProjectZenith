import numpy as np

from src.cell import Cell
from src.position import Position


class Grid:
    """A regular latitude/longitude grid of receiver cells.

    Cell (x, y) sits at the centre of its lat/lon box: x indexes longitude
    (west -> east) and y indexes latitude (south -> north). A cell's Position is
    (longitude_deg, latitude_deg, altitude_m=0).

    Receiver index used by the propagation code is ``y * width + x``, so a
    flat per-receiver array reshapes to ``(height, width)``.

    Cell objects are created lazily on first access: a 1000 x 1000 grid would
    otherwise allocate a million Python objects up front. Bulk calculations use
    the vectorised ``latitudes`` / ``longitudes`` / ``receiver_coordinates``.
    """

    def __init__(self, width, height, lat_range=(-90.0, 90.0), lon_range=(-180.0, 180.0)):
        if width <= 0 or height <= 0:
            raise ValueError("Grid dimensions must be positive")
        self.width = width
        self.height = height
        self.lat_range = (float(lat_range[0]), float(lat_range[1]))
        self.lon_range = (float(lon_range[0]), float(lon_range[1]))
        self._cells = {}

    @property
    def num_cells(self):
        return self.width * self.height

    def longitudes(self):
        """Longitude (deg) of cell centres along x, shape (width,)."""
        lo, hi = self.lon_range
        step = (hi - lo) / self.width
        return lo + step * (np.arange(self.width) + 0.5)

    def latitudes(self):
        """Latitude (deg) of cell centres along y, shape (height,)."""
        lo, hi = self.lat_range
        step = (hi - lo) / self.height
        return lo + step * (np.arange(self.height) + 0.5)

    def receiver_coordinates(self):
        """Flat (latitudes_deg, longitudes_deg) arrays of length width * height."""
        lon, lat = np.meshgrid(self.longitudes(), self.latitudes())  # shape (height, width)
        return lat.ravel(), lon.ravel()

    def receiver_index(self, x, y):
        self._check_bounds(x, y)
        return y * self.width + x

    def get_cell(self, x, y) -> Cell:
        self._check_bounds(x, y)
        cell = self._cells.get((x, y))
        if cell is None:
            lon = self.longitudes()[x]
            lat = self.latitudes()[y]
            cell = Cell(Position(float(lon), float(lat), 0), 0)
            self._cells[(x, y)] = cell
        return cell

    def _check_bounds(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError("Cell position out of bounds")
