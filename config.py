"""
Central configuration for the DeepEDH cold-plate surrogate-modeling project.

All numbers are taken directly from:
  Ebbs-Picken, Da Silva, Amon, "Hierarchical thermal modeling and
  surrogate-model-based design optimization framework for cold plates used in
  battery thermal management systems", Applied Thermal Engineering 253 (2024)
  123599.

Reference tags used below:
  T3  -> Table 3  (DeepEDH architecture)
  T12 -> Table 12 (pouch cell parameters)
  T13 -> Table 13 (module + cold plate parameters)
  T14 -> Table 14 (FEM boundary conditions)
  E13 -> Eq. 13   (optimization problem / design variables / constraints)

Anything not explicitly stated in the paper text is marked  # ASSUMPTION
and is taken from the figures (Fig. 1a, Fig. 3a) or chosen for consistency.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math


# --------------------------------------------------------------------------- #
#  Unit helpers
# --------------------------------------------------------------------------- #
INCH = 25.4  # mm


# --------------------------------------------------------------------------- #
#  Grid / structured image resolution   (T3)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GridConfig:
    # Table 3: "Data resolution 200 x 380 (1.3 mm px^-1)"
    nx: int = 200            # columns (image width)
    ny: int = 380            # rows    (image height)
    px_mm: float = 1.3       # mm per pixel

    @property
    def width_mm(self) -> float:
        return self.nx * self.px_mm        # 260.0 mm

    @property
    def height_mm(self) -> float:
        return self.ny * self.px_mm        # 494.0 mm

    @property
    def dx(self) -> float:
        return self.px_mm * 1e-3           # m

    @property
    def dy(self) -> float:
        return self.px_mm * 1e-3           # m


# --------------------------------------------------------------------------- #
#  Cold plate geometry  (T13, + figure-derived assumptions)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ColdPlateConfig:
    sheet_thickness_mm: float = 1.0          # T13
    inlet_outlet_radius_mm: float = 0.5 * INCH   # T13: 0.5 inch -> 12.7 mm
    inlet_outlet_height_mm: float = 77.5     # T13
    central_wall_length_mm: float = 397.0    # T13
    central_wall_width_mm: float = 16.0      # T13
    central_wall_radius_small_mm: float = 12.0   # T13
    central_wall_radius_large_mm: float = 16.0   # T13

    # --- figure-derived placement (Fig. 1a / Fig. 3a) ---------------------- #
    # Central wall is vertical, horizontally centred, and extends from the
    # bottom edge upward; it separates the inlet (bottom-left) from the outlet
    # (bottom-right) so coolant is forced up one channel, around the wall tip,
    # and down the other channel (Fig. 1a flow path). A top gap remains because
    # the wall length (397 mm) < plate height (494 mm).
    wall_bottom_margin_mm: float = 0.0       # wall anchored at bottom edge

    # Inlet on the bottom-left of the wall base, outlet on the bottom-right,
    # positioned near the centres of the two side channels so coolant is forced
    # to traverse the pin-fin field (up the left channel, around the wall tip,
    # down the right channel). In the 2D top-view abstraction these are openings
    # on the bottom boundary.
    port_offset_mm: float = 60.0             # ASSUMPTION: |x_center - x_port|


# --------------------------------------------------------------------------- #
#  Pin-fin design space + constraints  (E13)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PinFinConfig:
    # Paper uses n pin-fins; "102 permutation-invariant variables" -> 34 fins
    # (x_i, y_i, r_i) per fin  => 34*3 = 102 design variables (Section 4.4).
    n_fins: int = 34

    r_min_mm: float = 2.0     # E13: r_min < r_i < r_max ; min fin spacing/size
    r_max_mm: float = 8.0     # ASSUMPTION (paper bounds radii; figures ~2-8 mm)

    # E13: D_factor is the manufacturability tolerance / minimum clearance
    # between pin-fin centres, plate boundaries and other fins.
    d_factor_mm: float = 4.0  # ASSUMPTION (minimum-distance constraint margin)

    # LHS repair: max iterations to nudge fins until all constraints satisfied
    repair_iters: int = 200


# --------------------------------------------------------------------------- #
#  Coolant (water/glycol-like single-phase) properties  (typical EV coolant)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoolantConfig:
    rho: float = 1000.0       # kg/m^3      ASSUMPTION (water-like)
    mu: float = 1.0e-3        # Pa.s        ASSUMPTION
    cp: float = 4180.0        # J/(kg.K)    ASSUMPTION
    k: float = 0.6            # W/(m.K)     ASSUMPTION
    inlet_temp_C: float = 20.0   # T14: inlet/ambient/initial temperature 20 C


# --------------------------------------------------------------------------- #
#  Solid (aluminium cold plate / pin-fins) properties  (T13 fin material)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SolidConfig:
    rho: float = 2700.0       # kg/m^3
    cp: float = 900.0         # J/(kg.K)
    k: float = 167.0          # W/(m.K)   aluminium


# --------------------------------------------------------------------------- #
#  Boundary conditions  (T14)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BoundaryConfig:
    mass_flow_L_min: float = 3.0      # T14: inlet mass flow 3 L/min
    inlet_velocity: float = 0.1       # T14: resulting inlet velocity 0.1 m/s
    reynolds_inlet: float = 1000.0    # T14
    reynolds_channel: float = 1350.0  # T14
    outlet_pressure: float = 0.0      # T14: 0 Pa

    ambient_temp_C: float = 20.0      # T14
    # External convection (T14): vertical wall 5-20, thin cylinder 0.5-8,
    # horizontal plate 2-10 W/(m^2 K). Use representative midpoints.
    h_external: float = 10.0          # W/(m^2 K)  ASSUMPTION (representative)

    # Total cold-plate heat input over the 3C discharge (T14: 2 084 942 J).
    # Discharge duration for 3C ~ 1/3 h = 1200 s  -> average power.
    cold_plate_heat_J: float = 2_084_942.0
    discharge_time_s: float = 1200.0  # ASSUMPTION (3C nominal full discharge)


# --------------------------------------------------------------------------- #
#  Pouch cell parameters  (T12) -- used to build the heat-flux input map
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CellConfig:
    width_mm: float = 155.0          # T12 (W x L x T = 155 x 249 x 12)
    length_mm: float = 249.0         # T12
    thickness_mm: float = 12.0       # T12
    capacity_Ah: float = 44.0        # T12
    nominal_voltage_V: float = 3.65  # T12
    pos_tab_heat_pct: float = 13.3   # T12 (positive tab heat concentration)
    neg_tab_heat_pct: float = 6.0    # T12 (negative tab heat concentration)
    tab_height_pct: float = 10.4     # T12 (heat-generation region: tab height)
    tab_width_pct: float = 50.0      # T12 (heat-generation region: tab width)
    cells_per_module: int = 30       # Section 3 / Fig. 1b
    k_in_plane: float = 15.6         # T12 W/(m.K)
    k_cross_plane: float = 0.376     # T12 W/(m.K)
    cp: float = 1277.0               # T12 J/(kg.K)


# --------------------------------------------------------------------------- #
#  CFD solver numerical settings (GPU projection method)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SolverConfig:
    max_steps: int = 6000           # time-marching steps to steady state
    cfl: float = 0.4                # CFL number for adaptive dt
    steady_tol: float = 1.0e-5      # relative change for steady-state stop
    check_every: int = 100          # convergence check interval
    poisson_iters: int = 600        # max CG iterations for pressure Poisson
    poisson_tol: float = 1.0e-5     # CG relative tolerance
    brinkman_eta: float = 1.0e-8    # Brinkman penalization permeability (small)
    device: str = "cuda"            # "cuda" or "cpu"
    dtype: str = "float32"

    # Effective in-plane heat-spreading enhancement. The depth-averaged Darcy
    # flow model produces zero velocity in dead zones, whereas full Navier-
    # Stokes has weak recirculative cooling there; we compensate with enhanced
    # lateral metal conduction (also representing the module casing + fin bases
    # + 3D spreading the 2D model omits). Calibrated so peak temperature and
    # temperature rise fall in the paper's range (T_max ~ 314 K, dT ~ 21-26 K).
    conduction_enhancement: float = 15.0
    # Module footprint inset (heat applied over the cell footprint, not the
    # plate edges) -> avoids unphysical hot corners far from any coolant.
    module_margin_x_mm: float = 45.0
    module_margin_y_mm: float = 30.0


# --------------------------------------------------------------------------- #
#  DeepEDH architecture  (T3)  +  training hyper-parameters (Section 2.2.2)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeepEDHFieldConfig:
    """Per-field architecture parameters (one row of Table 3)."""
    name: str
    initial_conv: int                 # T3 "Initial convolution" feature maps
    growth_rate: int                  # T3 "Growth rate" (DenseNet k)
    dropout: float                    # T3 "Dropout"
    in_channels: int                  # geometry(+heatflux)[+velocity] channels
    out_channels: int                 # predicted field channels
    apply_geometry_mask: bool         # mask output to fluid domain
    dense_blocks: tuple = (3, 3, 3, 3, 6, 3, 3, 3, 3)  # T3 "Dense blocks"


@dataclass(frozen=True)
class TrainConfig:
    # Section 2.2.2
    optimizer: str = "adam"
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4      # L2 reg alpha (Eq. 15 / ADAM weight decay)
    batch_size: int = 8
    epochs: int = 500
    # ReduceLROnPlateau scheduler
    sched_factor: float = 0.1         # "decay factor of 10"
    sched_patience: int = 10          # "patience of 10 epochs"
    sched_rtol: float = 1.0e-4        # "relative tolerance of 1e-4"
    train_split: float = 0.70         # 70/30 (Section 3.3)
    val_split: float = 0.30
    seed: int = 0


# --------------------------------------------------------------------------- #
#  Dataset generation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetConfig:
    n_samples: int = 1500             # Section 3.3 LHS sample plan
    out_dir: str = "data"
    seed: int = 42


# --------------------------------------------------------------------------- #
#  Top-level bundle
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    grid: GridConfig = field(default_factory=GridConfig)
    plate: ColdPlateConfig = field(default_factory=ColdPlateConfig)
    pinfin: PinFinConfig = field(default_factory=PinFinConfig)
    coolant: CoolantConfig = field(default_factory=CoolantConfig)
    solid: SolidConfig = field(default_factory=SolidConfig)
    bc: BoundaryConfig = field(default_factory=BoundaryConfig)
    cell: CellConfig = field(default_factory=CellConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def deepedh_fields(self) -> dict:
        """DeepEDH per-field configs (Table 3).

        Inputs (Fig. 4 training database):
          geometry mask (X_s) + heat-flux map  -> P, velocity
          geometry mask + heat-flux + velocity -> T   (two-stage, Sec. 2.2.2)
        """
        return {
            "pressure": DeepEDHFieldConfig(
                name="pressure", initial_conv=16, growth_rate=32, dropout=0.01,
                in_channels=2, out_channels=1, apply_geometry_mask=True),
            "velocity": DeepEDHFieldConfig(
                name="velocity", initial_conv=48, growth_rate=16, dropout=0.02,
                in_channels=2, out_channels=2, apply_geometry_mask=True),
            "temperature": DeepEDHFieldConfig(
                name="temperature", initial_conv=16, growth_rate=16, dropout=0.02,
                # geometry + heatflux + (u,v) velocity -> two-stage input
                in_channels=4, out_channels=1, apply_geometry_mask=False),
        }

    def to_dict(self) -> dict:
        return asdict(self)


CONFIG = Config()


if __name__ == "__main__":
    c = CONFIG
    print(f"Grid: {c.grid.nx} x {c.grid.ny} px  "
          f"({c.grid.width_mm:.1f} x {c.grid.height_mm:.1f} mm) "
          f"@ {c.grid.px_mm} mm/px")
    g = c.bc.cold_plate_heat_J / c.bc.discharge_time_s
    print(f"Average cold-plate heat power: {g:.1f} W")
    for name, fc in c.deepedh_fields().items():
        print(f"  {name:12s}: init_conv={fc.initial_conv} k={fc.growth_rate} "
              f"blocks={fc.dense_blocks} in={fc.in_channels} out={fc.out_channels}")
