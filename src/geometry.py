"""
Cold-plate geometry: static domain (central wall + inlet/outlet) and pin-fin
rasterization onto the 200 x 380 structured grid.

Array convention
----------------
All 2D fields are stored as ``(ny, nx)`` arrays indexed ``[j, i]`` where
  i -> x (column, 0 .. nx-1), physical x = (i + 0.5) * px_mm
  j -> y (row,    0 .. ny-1), physical y = (j + 0.5) * px_mm
Row ``j = 0`` is the BOTTOM of the plate (y = 0), where the inlet/outlet sit.
For display, flip vertically (``origin='lower'`` in matplotlib).

The cold plate occupies the full rectangle [0, width_mm] x [0, height_mm].
The domain outer edge is a no-slip wall except for the inlet/outlet openings on
the bottom edge (j = 0).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import Config, CONFIG


@dataclass
class Domain:
    """Rasterized masks + coordinate grids for one cold-plate design."""
    # coordinate centres (mm)
    x: np.ndarray          # (nx,)
    y: np.ndarray          # (ny,)
    px_mm: float

    # masks, all (ny, nx) bool
    static_solid: np.ndarray   # central wall only (no fins)
    solid: np.ndarray          # central wall + pin-fins
    fluid: np.ndarray          # ~solid (within plate)
    inlet: np.ndarray          # inlet opening cells (bottom edge)
    outlet: np.ndarray         # outlet opening cells (bottom edge)

    # design parameters that produced ``solid``
    fins: np.ndarray | None = None     # (n, 3) -> (x_mm, y_mm, r_mm)

    @property
    def shape(self):
        return self.static_solid.shape

    def geometry_image(self) -> np.ndarray:
        """NN geometry input: 1.0 in fluid, 0.0 in solid (X_s mask)."""
        return self.fluid.astype(np.float32)


class GeometryBuilder:
    """Builds the static domain and rasterizes pin-fins."""

    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        g = cfg.grid
        self.nx, self.ny, self.px = g.nx, g.ny, g.px_mm
        # pixel-centre coordinates (mm)
        self.x = (np.arange(self.nx) + 0.5) * self.px
        self.y = (np.arange(self.ny) + 0.5) * self.px
        self.X, self.Y = np.meshgrid(self.x, self.y)   # (ny, nx)
        self._static_solid, self._inlet, self._outlet = self._build_static()

    # ------------------------------------------------------------------ #
    def _build_static(self):
        cfg = self.cfg
        p = cfg.plate
        w_mm = cfg.grid.width_mm
        xc = w_mm / 2.0                       # wall x-centre (mm)

        y_base = p.wall_bottom_margin_mm
        y_top = y_base + p.central_wall_length_mm
        half_w = p.central_wall_width_mm / 2.0
        r_bot = p.central_wall_radius_large_mm   # large circle at base
        r_top = p.central_wall_radius_small_mm   # small circle at tip

        X, Y = self.X, self.Y

        # vertical bar
        bar = (np.abs(X - xc) <= half_w) & (Y >= y_base) & (Y <= y_top)
        # rounded caps (and flow-splitting bulge at base)
        cap_bot = (X - xc) ** 2 + (Y - y_base) ** 2 <= r_bot ** 2
        cap_top = (X - xc) ** 2 + (Y - y_top) ** 2 <= r_top ** 2
        static_solid = bar | cap_bot | cap_top

        # inlet/outlet openings on the bottom edge (j = 0 row)
        r_port = p.inlet_outlet_radius_mm
        x_in = xc - p.port_offset_mm
        x_out = xc + p.port_offset_mm
        bottom = np.zeros((self.ny, self.nx), dtype=bool)
        bottom[0, :] = True
        inlet = bottom & (np.abs(X - x_in) <= r_port)
        outlet = bottom & (np.abs(X - x_out) <= r_port)

        # the wall base must not block the ports
        static_solid &= ~(inlet | outlet)
        return static_solid, inlet, outlet

    # ------------------------------------------------------------------ #
    def build(self, fins: np.ndarray | None = None) -> Domain:
        """Create a Domain. ``fins`` is (n, 3) array of (x_mm, y_mm, r_mm)."""
        solid = self._static_solid.copy()
        if fins is not None and len(fins) > 0:
            X, Y = self.X, self.Y
            for (fx, fy, fr) in fins:
                solid |= (X - fx) ** 2 + (Y - fy) ** 2 <= fr ** 2
        # never let fins block ports
        solid &= ~(self._inlet | self._outlet)
        fluid = ~solid
        return Domain(
            x=self.x, y=self.y, px_mm=self.px,
            static_solid=self._static_solid.copy(),
            solid=solid, fluid=fluid,
            inlet=self._inlet.copy(), outlet=self._outlet.copy(),
            fins=fins,
        )

    # ------------------------------------------------------------------ #
    def channel_region(self) -> np.ndarray:
        """Boolean mask of the valid region for pin-fin centres (E13, Fig 3a):
        inside the plate (with D_factor margin from edges), and not on the
        central wall."""
        cfg = self.cfg
        d = cfg.pinfin.d_factor_mm
        r_max = cfg.pinfin.r_max_mm
        margin = d + r_max
        X, Y = self.X, self.Y
        inside = ((X >= margin) & (X <= cfg.grid.width_mm - margin) &
                  (Y >= margin) & (Y <= cfg.grid.height_mm - margin))
        # exclude a dilated central wall band
        not_wall = ~self._dilate(self._static_solid, d + r_max)
        return inside & not_wall

    def _dilate(self, mask: np.ndarray, radius_mm: float) -> np.ndarray:
        """Cheap morphological dilation by ~radius via distance to True cells."""
        from scipy import ndimage
        rad_px = int(np.ceil(radius_mm / self.px))
        if rad_px <= 0:
            return mask
        struct = np.ones((2 * rad_px + 1, 2 * rad_px + 1), dtype=bool)
        return ndimage.binary_dilation(mask, structure=struct)


if __name__ == "__main__":
    gb = GeometryBuilder()
    dom = gb.build()
    print("Grid:", dom.shape)
    print("Static solid cells:", int(dom.static_solid.sum()))
    print("Inlet cells:", int(dom.inlet.sum()), "Outlet cells:", int(dom.outlet.sum()))
    print("Fluid fraction (no fins):", dom.fluid.mean())
    print("Pin-fin channel region cells:", int(gb.channel_region().sum()))
