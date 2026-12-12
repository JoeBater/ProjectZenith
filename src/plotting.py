"""Geographic heatmaps of received power."""
import matplotlib

matplotlib.use("Agg")  # headless-safe; figures are saved to file

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

# Single-hue sequential ramp (light = weak, dark = strong).
_SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
_NO_LOS_COLOUR = "#efefef"
_TEXT_PRIMARY = "#191919"
_TEXT_SECONDARY = "#666666"

POWER_CMAP = LinearSegmentedColormap.from_list("power_blue", _SEQUENTIAL_BLUE)
POWER_CMAP.set_bad(_NO_LOS_COLOUR)


def plot_satellite_heatmap(grid, power, satellite, floor_db=-60.0, ax=None, path=None,
                           equal_ground_scale=False):
    """Heatmap of one satellite's received power over a Grid.

    ``power`` is that satellite's column of the received-power matrix (length
    grid.num_cells). Values are shown in dB relative to the satellite's
    reference (nadir) power, clipped at ``floor_db``; cells with no line of
    sight are drawn in neutral grey. ``equal_ground_scale`` sets the aspect
    ratio so a degree of longitude at the grid's mid-latitude has its true
    ground length (use for small regional grids).
    """
    power = np.asarray(power, dtype=float).reshape(grid.height, grid.width)
    with np.errstate(divide="ignore"):
        rel_db = 10.0 * np.log10(power / satellite.reference_power)
    rel_db = np.ma.masked_where(power <= 0.0, np.maximum(rel_db, floor_db))

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    else:
        fig = ax.figure

    (lat0, lat1), (lon0, lon1) = grid.lat_range, grid.lon_range
    im = ax.imshow(rel_db, origin="lower", extent=(lon0, lon1, lat0, lat1), cmap=POWER_CMAP,
                   vmin=floor_db, vmax=0.0, interpolation="nearest", aspect="auto")
    if equal_ground_scale:
        ax.set_aspect(1.0 / np.cos(np.radians(0.5 * (lat0 + lat1))))
    ax.plot(satellite.longitude, satellite.latitude, marker="+", markersize=9,
            markeredgewidth=1.5, color=_TEXT_PRIMARY, linestyle="none")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Received power (dB rel. nadir)", color=_TEXT_SECONDARY)
    cbar.outline.set_visible(False)

    ax.set_title(f"Received power from {satellite.name} "
                 f"({satellite.orbit_altitude:.0f} km, {satellite.antenna!r})",
                 fontsize=9, color=_TEXT_PRIMARY, loc="left")
    ax.set_xlabel("Longitude (°)", color=_TEXT_SECONDARY)
    ax.set_ylabel("Latitude (°)", color=_TEXT_SECONDARY)
    ax.tick_params(colors=_TEXT_SECONDARY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [plt.Line2D([], [], marker="+", color=_TEXT_PRIMARY, linestyle="none",
                          label="Subsatellite point")]
    if np.ma.count_masked(rel_db):
        handles.append(Patch(facecolor=_NO_LOS_COLOUR, edgecolor=_TEXT_SECONDARY,
                             linewidth=0.5, label="No line of sight"))
    ax.legend(handles=handles, loc="lower left", fontsize=7, frameon=True, framealpha=0.9)

    if path is not None:
        fig.savefig(path, bbox_inches="tight")
    if own_fig and path is not None:
        plt.close(fig)
    return fig, ax
