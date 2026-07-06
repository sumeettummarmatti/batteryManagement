"""
GPU flow + conjugate-heat-transfer solver for the cold-plate dataset.

Physical model
--------------
The cold plate is thin (sheet thickness ~1 mm, Table 13) compared with its
in-plane extent (260 x 494 mm). Depth-averaged flow in such a thin gap is a
Hele-Shaw / Darcy flow: the in-plane velocity is proportional to the pressure
gradient through a mobility lambda = K / mu, with K = h^2 / 12 the gap
permeability. Pin-fins and the central wall are impermeable solids (lambda -> 0).
This yields a mass-conserving, divergence-controlled velocity field from a single
linear elliptic solve -- robust across the 1500 random geometries used for
training, unlike fragile time-marching of the full Navier-Stokes equations.

  flow      :  div(lambda grad p) = source ,   u = -lambda grad p
  heat (CHT):  rho cp (u . grad T) - div(k grad T) + h_v T = Q

with conjugate conductivity (k = k_fluid in coolant, k_solid in aluminium) and
no advection inside solids. The original paper solves full laminar Navier-Stokes
in COMSOL; this depth-averaged surrogate reproduces the same qualitative field
structure (flow accelerating through fin gaps, recirculation-free channel flow,
hotspots between widely spaced fins) needed to train the DeepEDH networks, while
remaining fully reproducible without a commercial FEM package.

All solves are matrix-free on the GPU:
  pressure -> Conjugate Gradient (SPD)
  heat     -> BiCGStab (non-symmetric due to advection)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from config import Config, CONFIG
from src.geometry import Domain


# --------------------------------------------------------------------------- #
#  Matrix-free Krylov solvers (torch, batch-free, single field)
# --------------------------------------------------------------------------- #
def cg(matvec, b, x0=None, tol=1e-5, max_iter=600):
    """Conjugate Gradient for SPD systems A x = b. ``matvec`` is A applied."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    p = r.clone()
    rs_old = torch.sum(r * r)
    bnorm = torch.sqrt(torch.sum(b * b)) + 1e-30
    for _ in range(max_iter):
        Ap = matvec(p)
        alpha = rs_old / (torch.sum(p * Ap) + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r * r)
        if torch.sqrt(rs_new) / bnorm < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


def bicgstab(matvec, b, x0=None, tol=1e-5, max_iter=2000, Minv=None):
    """Jacobi-preconditioned BiCGStab for general (non-symmetric) A x = b.

    ``Minv`` is an elementwise diagonal preconditioner (1 / diag(A)); if None,
    no preconditioning is applied.
    """
    if Minv is None:
        Minv = torch.ones_like(b)
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    r_hat = r.clone()
    rho = alpha = omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    bnorm = torch.sqrt(torch.sum(b * b)) + 1e-30
    for _ in range(max_iter):
        rho_new = torch.sum(r_hat * r)
        beta = (rho_new / (rho + 1e-30)) * (alpha / (omega + 1e-30))
        p = r + beta * (p - omega * v)
        phat = Minv * p
        v = matvec(phat)
        alpha = rho_new / (torch.sum(r_hat * v) + 1e-30)
        s = r - alpha * v
        if torch.sqrt(torch.sum(s * s)) / bnorm < tol:
            x = x + alpha * phat
            break
        shat = Minv * s
        t = matvec(shat)
        omega = torch.sum(t * s) / (torch.sum(t * t) + 1e-30)
        x = x + alpha * phat + omega * shat
        r = s - omega * t
        rho = rho_new
        if torch.sqrt(torch.sum(r * r)) / bnorm < tol:
            break
    return x


# --------------------------------------------------------------------------- #
@dataclass
class FlowHeatFields:
    P: np.ndarray      # pressure (Pa), (ny, nx)
    u: np.ndarray      # x-velocity (m/s)
    v: np.ndarray      # y-velocity (m/s)
    speed: np.ndarray  # |velocity| (m/s)
    T: np.ndarray      # temperature (deg C)


class FlowHeatSolver:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        dev = cfg.solver.device
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        self.device = torch.device(dev)
        self.dtype = torch.float32 if cfg.solver.dtype == "float32" else torch.float64
        self.h = cfg.grid.dx                       # m (square cells)
        # physical permeability / mobility
        K_fluid = (cfg.plate.sheet_thickness_mm * 1e-3) ** 2 / 12.0   # m^2
        self.lam_fluid = K_fluid / cfg.coolant.mu                     # mobility
        self.lam_solid = self.lam_fluid * 1e-6                        # blocked

    def _t(self, a):
        return torch.as_tensor(a, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _face_harmonic(c):
        """Harmonic-mean face conductances from a cell field c (ny,nx).
        returns (cx:(ny,nx-1) between i,i+1 ; cy:(ny-1,nx) between j,j+1)."""
        cx = 2 * c[:, :-1] * c[:, 1:] / (c[:, :-1] + c[:, 1:] + 1e-30)
        cy = 2 * c[:-1, :] * c[1:, :] / (c[:-1, :] + c[1:, :] + 1e-30)
        return cx, cy

    def _elliptic_matvec(self, cx, cy, dirichlet):
        """Return matvec for A x = -div(c grad x), SPD, with Dirichlet cells
        held at zero (their rows/cols removed from the system)."""
        free = (~dirichlet).to(self.dtype)

        def matvec(x):
            x = x * free                       # enforce Dirichlet = 0
            ax = torch.zeros_like(x)
            # east/west faces (cx between column i and i+1)
            fe = cx * (x[:, :-1] - x[:, 1:])   # flux out of left cell to right
            ax[:, :-1] += fe
            ax[:, 1:] -= fe
            # north/south faces (cy between row j and j+1)
            fn = cy * (x[:-1, :] - x[1:, :])
            ax[:-1, :] += fn
            ax[1:, :] -= fn
            return ax * free
        return matvec

    # ------------------------------------------------------------------ #
    def solve_flow(self, dom: Domain):
        cfg = self.cfg
        fluid = self._t(dom.fluid.astype(np.float32))
        lam = self.lam_solid + (self.lam_fluid - self.lam_solid) * fluid
        cx, cy = self._face_harmonic(lam)

        dirichlet = self._t(dom.outlet.astype(np.float32)).bool()   # p = 0 outlet
        matvec = self._elliptic_matvec(cx, cy, dirichlet)

        # source: inject unit flux at inlet cells (leaves through outlet sink)
        b = self._t(dom.inlet.astype(np.float32))
        b = b / (b.sum() + 1e-30)
        b = b * (~dirichlet).to(self.dtype)

        p = cg(matvec, b, tol=cfg.solver.poisson_tol,
               max_iter=cfg.solver.poisson_iters)

        # Conservative Darcy velocity from face fluxes (mass-consistent, and
        # exactly zero across fluid-solid interfaces since the face mobility is
        # the harmonic mean -> avoids spurious velocity spikes inside solids).
        h = self.h
        flux_x = cx * (p[:, :-1] - p[:, 1:]) / h        # (ny, nx-1) at x-faces
        flux_y = cy * (p[:-1, :] - p[1:, :]) / h        # (ny-1, nx) at y-faces
        u = torch.zeros_like(p)
        v = torch.zeros_like(p)
        u[:, 1:-1] = 0.5 * (flux_x[:, :-1] + flux_x[:, 1:])
        u[:, 0] = flux_x[:, 0]; u[:, -1] = flux_x[:, -1]
        v[1:-1, :] = 0.5 * (flux_y[:-1, :] + flux_y[1:, :])
        v[0, :] = flux_y[0, :]; v[-1, :] = flux_y[-1, :]
        u = u * fluid
        v = v * fluid

        # rescale to the prescribed inlet velocity (Table 14: 0.1 m/s)
        inlet = self._t(dom.inlet.astype(np.float32)).bool()
        inlet_speed = torch.sqrt(u[inlet] ** 2 + v[inlet] ** 2).mean() + 1e-30
        scale = cfg.bc.inlet_velocity / inlet_speed
        u, v, p = u * scale, v * scale, p * scale
        flux_x = flux_x * scale                # face velocities (m/s)
        flux_y = flux_y * scale
        p = p - p[dom.outlet].mean()           # reference outlet pressure = 0
        p = p * self._t(dom.fluid.astype(np.float32))
        return p, u, v, flux_x, flux_y

    # ------------------------------------------------------------------ #
    def solve_heat(self, dom: Domain, flux_x, flux_y, q_flux):
        """Steady conjugate advection-diffusion via red-black SOR on the
        CONSERVATIVE upwind finite-volume discretization driven by the
        divergence-free Darcy face fluxes (guaranteed M-matrix -> stable,
        monotone, convergent). Solves for theta = T - T_in.

        ``flux_x`` (ny, nx-1) and ``flux_y`` (ny-1, nx) are face velocities
        (m/s): flux_x>0 means flow from column i to i+1, flux_y>0 from row
        j to j+1.
        """
        cfg = self.cfg
        fluid = self._t(dom.fluid.astype(np.float32))
        solid = 1.0 - fluid
        h = self.h
        t = cfg.plate.sheet_thickness_mm * 1e-3       # plate thickness (m)

        # Depth-averaged (area-form) conjugate heat balance, all terms in W/m^2:
        #   rho cp t (u . grad T) - div(k_eff grad T) + h_v T = q_flux
        # The cold plate is aluminium under the whole footprint (1 mm base sheet
        # + pin-fins), so heat conducts laterally through the metal everywhere
        # to reach the flowing coolant, which then advects it to the outlet.
        # Effective in-plane conductance k_eff = (k_alu + extra fin metal
        # + coolant) * thickness   [W/K].
        k_eff = cfg.solid.k * (1.0 + solid) + cfg.coolant.k * fluid
        k_eff = k_eff * t * cfg.solver.conduction_enhancement   # W/K
        kx_f, ky_f = self._face_harmonic(k_eff)       # harmonic face values

        rho_cp_t = cfg.coolant.rho * cfg.coolant.cp * t   # advection (J/(m^2 K))
        q = self._t(q_flux)                           # W/m^2 (heat into plate)

        ny, nx = fluid.shape
        z = torch.zeros((ny, nx), dtype=self.dtype, device=self.device)

        # face mass-flux conductances (W/(m^2 K) after /h): rho_cp_t v_face / h
        Fx = rho_cp_t * flux_x / h                     # (ny, nx-1)
        Fy = rho_cp_t * flux_y / h                     # (ny-1, nx)

        # neighbour coefficients = diffusion + conservative upwind inflow
        aW = z.clone(); aE = z.clone(); aS = z.clone(); aN = z.clone()
        out_diag = z.clone()                          # outflow -> diagonal sink

        # --- x-faces (between column i and i+1) ---
        kx = kx_f / h ** 2
        # east face of cell i  (= west face of cell i+1), flux Fx[:, i]
        aE[:, :-1] += kx + torch.clamp(-Fx, min=0.0)  # neighbour i+1 -> i (inflow if Fx<0)
        out_diag[:, :-1] += torch.clamp(Fx, min=0.0)  # outflow east if Fx>0
        aW[:, 1:] += kx + torch.clamp(Fx, min=0.0)    # neighbour i -> i+1 (inflow if Fx>0)
        out_diag[:, 1:] += torch.clamp(-Fx, min=0.0)  # outflow west if Fx<0
        # --- y-faces (between row j and j+1) ---
        ky = ky_f / h ** 2
        aN[:-1, :] += ky + torch.clamp(-Fy, min=0.0)
        out_diag[:-1, :] += torch.clamp(Fy, min=0.0)
        aS[1:, :] += ky + torch.clamp(Fy, min=0.0)
        out_diag[1:, :] += torch.clamp(-Fy, min=0.0)

        # external convective loss on perimeter cells (area-form, minor)
        h_v = z.clone()
        h_loss = cfg.bc.h_external
        h_v[0, :] = h_loss; h_v[-1, :] = h_loss
        h_v[:, 0] = h_loss; h_v[:, -1] = h_loss

        aP = aW + aE + aS + aN + out_diag + h_v

        # Dirichlet: theta = 0 at inlet (coolant enters at T_in). Set those
        # rows to identity so theta_inlet = 0.
        inlet = dom.inlet
        b = q.clone()

        # assemble + solve the sparse M-matrix system on CPU (exact, robust)
        T = self._sparse_heat_solve(
            aP.cpu().numpy(), aW.cpu().numpy(), aE.cpu().numpy(),
            aS.cpu().numpy(), aN.cpu().numpy(), b.cpu().numpy(), inlet)
        T = self._t(np.clip(T, 0.0, None) + cfg.coolant.inlet_temp_C)
        return T

    @staticmethod
    def _sparse_heat_solve(aP, aW, aE, aS, aN, b, inlet):
        """Assemble the conservative-upwind 5-point M-matrix and solve directly.
        ``inlet`` (ny,nx) bool marks Dirichlet theta = 0 cells. Returns theta."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        ny, nx = aP.shape
        N = ny * nx
        idx = np.arange(N).reshape(ny, nx)

        # inlet rows -> identity (theta = 0)
        aP = aP.copy(); aW = aW.copy(); aE = aE.copy()
        aS = aS.copy(); aN = aN.copy(); b = b.copy()
        aP[inlet] = 1.0
        aW[inlet] = aE[inlet] = aS[inlet] = aN[inlet] = 0.0
        b[inlet] = 0.0

        rows = [idx.ravel()]
        cols = [idx.ravel()]
        vals = [aP.ravel()]
        # west neighbour (i-1): owner cells with i>0
        rows.append(idx[:, 1:].ravel()); cols.append(idx[:, :-1].ravel())
        vals.append(-aW[:, 1:].ravel())
        # east neighbour (i+1)
        rows.append(idx[:, :-1].ravel()); cols.append(idx[:, 1:].ravel())
        vals.append(-aE[:, :-1].ravel())
        # south neighbour (j-1)
        rows.append(idx[1:, :].ravel()); cols.append(idx[:-1, :].ravel())
        vals.append(-aS[1:, :].ravel())
        # north neighbour (j+1)
        rows.append(idx[:-1, :].ravel()); cols.append(idx[1:, :].ravel())
        vals.append(-aN[:-1, :].ravel())

        A = sparse.csr_matrix(
            (np.concatenate(vals).astype(np.float64),
             (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        theta = spsolve(A, b.ravel().astype(np.float64))
        return theta.reshape(ny, nx).astype(np.float32)

    # ------------------------------------------------------------------ #
    def solve(self, dom: Domain, q_flux: np.ndarray) -> FlowHeatFields:
        with torch.no_grad():
            p, u, v, flux_x, flux_y = self.solve_flow(dom)
            T = self.solve_heat(dom, flux_x, flux_y, q_flux)
            speed = torch.sqrt(u ** 2 + v ** 2)
        to = lambda x: x.detach().cpu().numpy().astype(np.float32)
        return FlowHeatFields(P=to(p), u=to(u), v=to(v),
                              speed=to(speed), T=to(T))


# --------------------------------------------------------------------------- #
#  Module heat-flux input map  (single module -> same for all designs)
# --------------------------------------------------------------------------- #
def build_heat_flux_map(cfg: Config = CONFIG) -> np.ndarray:
    """Striped module heat-flux map q(x,y) [W/m^2] (Fig. 4 'Heat flux').

    15 cell pairs span the plate length (y); each pair contributes a band,
    with elevated heat at the positive/negative tab columns (Table 12).
    Normalised so the area-average equals the cold-plate average heat flux.
    """
    g = cfg.grid
    ny, nx = g.ny, g.nx
    y = (np.arange(ny) + 0.5) * g.px_mm
    x = (np.arange(nx) + 0.5) * g.px_mm
    X, Y = np.meshgrid(x, y)

    n_pairs = 15                                   # 30 cells in 15 pairs
    band = ny / n_pairs
    # base band pattern (slight inter-cell modulation)
    base = 1.0 + 0.15 * np.cos(2 * np.pi * Y / band)

    # tab columns: positive tab (higher conc.) and negative tab
    w = g.width_mm
    pos_x = 0.30 * w
    neg_x = 0.70 * w
    tab_w = 0.10 * w
    pos = (cfg.cell.pos_tab_heat_pct / 6.0) * np.exp(-((X - pos_x) / tab_w) ** 2)
    neg = (cfg.cell.neg_tab_heat_pct / 6.0) * np.exp(-((X - neg_x) / tab_w) ** 2)
    qmap = base * (1.0 + pos + neg)

    # module footprint mask: heat only over the cell stack area, not plate edges
    mx = cfg.solver.module_margin_x_mm
    my = cfg.solver.module_margin_y_mm
    mask = ((X > mx) & (X < g.width_mm - mx) &
            (Y > my) & (Y < g.height_mm - my)).astype(np.float32)
    qmap = qmap * mask

    # normalise to physical average heat flux over the whole plate area
    avg_power = cfg.bc.cold_plate_heat_J / cfg.bc.discharge_time_s    # W
    area = (g.width_mm * 1e-3) * (g.height_mm * 1e-3)                 # m^2
    avg_flux = avg_power / area                                       # W/m^2
    qmap = qmap / (qmap.mean() + 1e-9) * avg_flux
    return qmap.astype(np.float32)


if __name__ == "__main__":
    from src.geometry import GeometryBuilder
    from src.sampling import DesignSampler

    gb = GeometryBuilder()
    sampler = DesignSampler(seed=1)
    fins = sampler.sample(1)[0]
    dom = gb.build(fins)
    qmap = build_heat_flux_map()

    solver = FlowHeatSolver()
    f = solver.solve(dom, qmap)
    print("device:", solver.device)
    print(f"P   [Pa]   : min {f.P.min():8.3f}  max {f.P.max():8.3f}  "
          f"dP {f.P.max()-f.P.min():8.3f}")
    print(f"speed[m/s] : min {f.speed.min():.4f}  max {f.speed.max():.4f}  "
          f"mean {f.speed[dom.fluid].mean():.4f}")
    print(f"T   [degC] : min {f.T.min():7.3f}  max {f.T.max():7.3f}  "
          f"dT {f.T.max()-f.T.min():7.3f}")
    print(f"heat-flux  : mean {qmap.mean():.1f} W/m^2  max {qmap.max():.1f}")
