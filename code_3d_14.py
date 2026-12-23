# ==============================================================================
# N-Body Planetary Formation Simulation — Version 14 (1PN Star + True Time Scale)
# Architecture:
#   - Scenarios: [1] 2-Planet Binary | [2] Planet + Moons/Ring | [3] Solar System (1PN)
#                [4] Oblique Planetary Collision (30/70 - 70/30)
#   - Gravity:   100% GPU-Resident 64-bit Morton Z-Order LBVH (O(N log N), Exact AABB,
#                Plummer-Softened Mixed FP32/FP64, Zero Substep Host Sync) + 1PN Star
#   - Contact:   Dynamic-Sized VRAM Atomic 3D Spatial-Hash Grid + Normal/Tangential Damping
#   - Protostar: Single Massive Sink Particle (Momentum-Conserving Accretion, Zero Blowups)
#   - Telemetry: 20-Thread AVX2 Parallel Numba Packer + Cached QPixmap Live Graphs
#   - Controls:  [Space] Pause/Play | [R] Restart | [Left/Right] Scrub | [Click Graph] Seek
# ==============================================================================

import os
import gc
import ctypes
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

os.environ["OMP_WAIT_POLICY"] = "ACTIVE"
os.environ["KMP_BLOCKTIME"] = "200"

from math import sqrt, sin, cos, pi, radians, floor, ceil, log2
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from qtpy import QtCore, QtGui, QtWidgets
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLSphereMapper
from vtkmodules.vtkRenderingCore import vtkActor, vtkTextActor

# Hint NVIDIA Optimus driver to wake the discrete GPU before creating CUDA/OpenGL contexts
try:
    ctypes.WinDLL("nvapi64.dll")
except Exception:
    pass

# Optional CUDA GPU backend (CuPy RawKernel + pinned DMA buffers)
try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA path could not be detected.*")
        import cupy as cp
        import cupyx
    HAS_CUPY = True
except Exception:
    cp = None
    cupyx = None
    HAS_CUPY = False

NUM_BAKE_THREADS = max(1, os.cpu_count() or 12)
set_num_threads(NUM_BAKE_THREADS)

# ==============================================================================
# BASE PHYSICS & SIMULATION CONSTANTS
# ==============================================================================
G = 0.05
dt = 0.05
GRAVITY_SUBSTEPS = 2       # Outer symplectic gravity steps per frame (dt_g = 0.025)
CONTACT_SUBSTEPS = 4       # Inner Lagrangian contact/Rayleigh substeps per gravity step (8/frame)
PARTICLE_RADIUS = 6.0      # Exact 3D world-space radius for disk particles
GRAVITY_SOFTENING = PARTICLE_RADIUS * 2.0
GRAVITY_EPS_SQ = GRAVITY_SOFTENING * GRAVITY_SOFTENING
MIN_MASS = 5.0e3           # Lightest disk mass (Blue)
MAX_MASS = 30.0e3          # Heaviest disk mass (Red)
PARALLEL_THRESHOLD = 300   # Use multi-threading once N is large enough to benefit
PLAYBACK_FPS = 30          # Target playback frame rate (30 Hz)

# SI reference constants used to display true physical time scale
G_SI = 6.67430e-11
M_EARTH_KG = 5.9722e24
R_EARTH_M = 6.3710e6
M_SUN_KG = 1.9885e30
AU_M = 1.495978707e11

# Barnes-Hut Multipole Opening Angle (theta = 0.55 gives < 0.2% force error at ~50x speedup)
BH_THETA = 0.55

# Soft-Sphere Elastic Potential (V_contact = 0.5 * k * delta^2)
DT_G = dt / GRAVITY_SUBSTEPS
DT_C = DT_G / CONTACT_SUBSTEPS
M_EFF_MIN = (MIN_MASS * MIN_MASS) / (MIN_MASS + MIN_MASS)
K_CONTACT = M_EFF_MIN * ((0.35 / DT_C) ** 2)   # Stable spring constant for disk-disk collisions
AXIAL_TILT_DEG = 10.0                          # Tilt of the cloud's rotation axis in degrees

# Conversion between simulation angular speed (rad/sim-unit) and playback RPM
SIM_OMEGA_TO_RPM = (60.0 * PLAYBACK_FPS * dt) / (2.0 * pi)

SCENARIO_PRESETS = {
    "1": {
        "name": "2-Planet Binary Formation",
        "inner_orbit_frac": 0.25,
        "outer_orbit_boost": 0.36,
        "orbit_profile_exp": 0.7,
        "polar_flatten": 1.00,
        "radial_exp": 0.65,
        "inner_radius": 25.0,
        "tangential_disp": 0.10,
        "tangential_fric_ratio": 0.00,
        "rayleigh_zeta": 0.42,
        "use_sink_star": False,
        "use_collision_bodies": False,
        "use_relativity_1pn": False,
        "rel_c_mult": 0.0,
        "star_mass_ratio": 0.0,
        "star_init_radius": 0.0,
    },
    "2": {
        "name": "Planet with Moons / Ring",
        "inner_orbit_frac": 0.04,
        "outer_orbit_boost": 0.50,
        "orbit_profile_exp": 2.5,
        "polar_flatten": 0.45,
        "radial_exp": 0.65,
        "inner_radius": 25.0,
        "tangential_disp": 0.08,
        "tangential_fric_ratio": 0.25,
        "rayleigh_zeta": 0.42,
        "use_sink_star": False,
        "use_collision_bodies": False,
        "use_relativity_1pn": False,
        "rel_c_mult": 0.0,
        "star_mass_ratio": 0.0,
        "star_init_radius": 0.0,
    },
    "3": {
        "name": "Solar System-Like (Sink Star + 1PN)",
        "inner_orbit_frac": 0.94,
        "outer_orbit_boost": 0.04,
        "orbit_profile_exp": 1.0,
        "polar_flatten": 0.06,
        "radial_exp": 0.85,
        "inner_radius": 180.0,
        "tangential_disp": 0.04,
        "tangential_fric_ratio": 0.25,
        "rayleigh_zeta": 0.42,
        "use_sink_star": True,
        "use_collision_bodies": False,
        "use_relativity_1pn": True,     # 1PN relativistic gravity correction near the star
        "rel_c_mult": 10.0,             # c_sim = 10x inner orbital speed (visible precession)
        "star_mass_ratio": 6.0,         # Star mass = 6x total disk mass (~85.7% of system)
        "star_init_radius": 70.0,       # Large visual & accretion radius (grows as m^(1/3))
    },
    "4": {
        "name": "Oblique Planetary Collision (30/70-70/30)",
        "inner_orbit_frac": 0.0,
        "outer_orbit_boost": 0.0,
        "orbit_profile_exp": 1.0,
        "polar_flatten": 1.0,
        "radial_exp": 1.0,
        "inner_radius": 0.0,
        "tangential_disp": 0.0,
        "tangential_fric_ratio": 0.00,  # Zero surface shear drag to retain spin
        "rayleigh_zeta": 0.14,          # Moderate damping to cool debris disk so it clumps
        "use_sink_star": False,
        "use_collision_bodies": True,
        "use_relativity_1pn": False,
        "rel_c_mult": 0.0,
        "star_mass_ratio": 0.0,
        "star_init_radius": 0.0,
        "impact_param_frac": 0.62,      # More grazing for higher angular momentum transfer
        "impact_vel_esc_mult": 1.28,    # Keeps stripped material bound enough to form a moon
    },
}


def compute_dynamic_hash_size(n_particles):
    """Selects a power-of-2 spatial hash table size >= 4*N (load factor <= 0.25)."""
    target = max(131072, n_particles * 4)
    bits = min(22, max(17, int(ceil(log2(target)))))  # Up to 4,194,304 buckets (16 MB)
    return 1 << bits


def format_duration(seconds):
    """Formats seconds into 'Xm YYs' for clean terminal ETA/elapsed display."""
    secs = max(0, int(round(seconds)))
    mins, rem_secs = divmod(secs, 60)
    return f"{mins}m {rem_secs:02d}s"


def compute_real_time_scale(scenario_id, total_mass_sim, star_mass_sim, r_planet_est, r_outer_sim):
    """Returns (seconds_per_sim_unit, scale_label) mapping sim units to real SI time."""
    if scenario_id == "3":
        # Map sink star -> 1 Solar Mass, outer disk edge -> 30 AU (Neptune orbit)
        m0 = M_SUN_KG / max(star_mass_sim, 1e-12)
        l0 = (30.0 * AU_M) / max(r_outer_sim, 1e-12)
        label = "1 M_sun, 30 AU disk"
    elif scenario_id == "4":
        # Map combined colliding pair -> 1.1 Earth masses, r_planet_est -> 1 R_earth
        m0 = (1.1 * M_EARTH_KG) / max(total_mass_sim, 1e-12)
        l0 = R_EARTH_M / max(r_planet_est, 1e-12)
        label = "1.1 M_earth, R_earth"
    else:
        # Cases 1 & 2: Map total system mass -> 1 Earth mass, r_planet_est -> 1 R_earth
        m0 = M_EARTH_KG / max(total_mass_sim, 1e-12)
        l0 = R_EARTH_M / max(r_planet_est, 1e-12)
        label = "1 M_earth, R_earth"

    t0_sec = sqrt((G / G_SI) * (l0 ** 3) / m0)
    return t0_sec, label


def format_phys_time(seconds):
    """Formats real physical seconds into s / min / hr / d / yr."""
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f} min"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.1f} hr"
    if seconds < 365.25 * 86400.0:
        return f"{seconds / 86400.0:.1f} d"
    return f"{seconds / (365.25 * 86400.0):.2f} yr"


def alloc_pinned(shape, dtype):
    """Allocates page-locked host memory for fast zero-copy PCIe DMA transfers."""
    if HAS_CUPY and cupyx is not None:
        try:
            return cupyx.empty_pinned(shape, dtype=dtype)
        except Exception:
            pass
    return np.empty(shape, dtype=dtype)


def build_packed_sphere_positions(n_pts, radius_p, rng):
    """Generates n_pts positions inside a sphere with zero initial overlap."""
    spacing = 2.08 * radius_p
    r_est = spacing * ((3.0 * n_pts / (4.0 * pi)) ** (1.0 / 3.0))
    half_cells = int(ceil(r_est / spacing)) + 1

    coords = np.arange(-half_cells, half_cells + 1, dtype=np.float64) * spacing
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    dist_sq = np.sum(pts * pts, axis=1)

    sel = np.argpartition(dist_sq, n_pts - 1)[:n_pts]
    chosen = pts[sel].copy()
    chosen += rng.uniform(-0.04, 0.04, size=chosen.shape) * radius_p
    body_radius = float(np.sqrt(np.max(dist_sq[sel]))) + radius_p
    return chosen, body_radius


# ==============================================================================
# PHASE 1A: NUMBA CPU KERNELS (Multi-Threaded Telemetry + CPU Fallback Physics)
# ==============================================================================

@njit(fastmath=True)
def build_spatial_grid(pos, alive, grid_head, grid_next, inv_cell, hash_size, hash_mask, skip_zero):
    """O(N) insertion of active disk particles into the 3D spatial hash grid."""
    n = pos.shape[0]
    for k in range(hash_size):
        grid_head[k] = -1

    start_i = 1 if skip_zero else 0
    for i in range(start_i, n):
        if alive[i] == 0:
            grid_next[i] = -1
            continue
        cx = int(floor(pos[i, 0] * inv_cell))
        cy = int(floor(pos[i, 1] * inv_cell))
        cz = int(floor(pos[i, 2] * inv_cell))
        h = ((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) & hash_mask
        grid_next[i] = grid_head[h]
        grid_head[h] = i


@njit(fastmath=True)
def apply_sink_accretion_cpu(
    pos, vel, masses, sqrt_masses, inv_masses, alive,
    star_radius_arr, star_m0, star_r0, part_radius
):
    """Absorbs any active disk particle touching the sink star (index 0), conserving mass & momentum."""
    sx = pos[0, 0]
    sy = pos[0, 1]
    sz = pos[0, 2]
    m_star = masses[0]
    px_star = m_star * vel[0, 0]
    py_star = m_star * vel[0, 1]
    pz_star = m_star * vel[0, 2]
    rx_star = m_star * sx
    ry_star = m_star * sy
    rz_star = m_star * sz

    capture_r = star_radius_arr[0] + part_radius
    capture_r_sq = capture_r * capture_r
    absorbed = 0
    n = pos.shape[0]

    for i in range(1, n):
        if alive[i] == 0:
            continue
        dx = pos[i, 0] - sx
        dy = pos[i, 1] - sy
        dz = pos[i, 2] - sz
        if dx * dx + dy * dy + dz * dz <= capture_r_sq:
            mi = masses[i]
            m_star += mi
            px_star += mi * vel[i, 0]
            py_star += mi * vel[i, 1]
            pz_star += mi * vel[i, 2]
            rx_star += mi * pos[i, 0]
            ry_star += mi * pos[i, 1]
            rz_star += mi * pos[i, 2]

            alive[i] = 0
            masses[i] = 0.0
            sqrt_masses[i] = 0.0
            inv_masses[i] = 0.0
            vel[i, 0] = 0.0
            vel[i, 1] = 0.0
            vel[i, 2] = 0.0
            absorbed += 1

    if absorbed > 0:
        masses[0] = m_star
        sqrt_masses[0] = sqrt(m_star)
        inv_masses[0] = 1.0 / m_star
        pos[0, 0] = rx_star / m_star
        pos[0, 1] = ry_star / m_star
        pos[0, 2] = rz_star / m_star
        vel[0, 0] = px_star / m_star
        vel[0, 1] = py_star / m_star
        vel[0, 2] = pz_star / m_star
        star_radius_arr[0] = star_r0 * ((m_star / star_m0) ** (1.0 / 3.0))

    # Park absorbed particles inside the star so camera clipping bounds stay tight
    nsx = pos[0, 0]
    nsy = pos[0, 1]
    nsz = pos[0, 2]
    for i in range(1, n):
        if alive[i] == 0:
            pos[i, 0] = nsx
            pos[i, 1] = nsy
            pos[i, 2] = nsz


@njit(parallel=True, fastmath=True)
def add_1pn_star_cpu(pos, vel, acc_g, masses, alive, G_const, inv_c_sq, eps_sq):
    """Adds 1st-order Post-Newtonian (1PN) relativistic gravity correction from the sink star."""
    n = pos.shape[0]
    sx = pos[0, 0]
    sy = pos[0, 1]
    sz = pos[0, 2]
    svx = vel[0, 0]
    svy = vel[0, 1]
    svz = vel[0, 2]
    gm = G_const * masses[0]

    for i in prange(1, n):
        if alive[i] == 0:
            continue
        rx = pos[i, 0] - sx
        ry = pos[i, 1] - sy
        rz = pos[i, 2] - sz
        r2 = rx * rx + ry * ry + rz * rz + eps_sq
        r = sqrt(r2)
        inv_r = 1.0 / r
        inv_r3 = inv_r * inv_r * inv_r

        vx = vel[i, 0] - svx
        vy = vel[i, 1] - svy
        vz = vel[i, 2] - svz
        v2 = vx * vx + vy * vy + vz * vz
        r_dot_v = rx * vx + ry * vy + rz * vz

        pre = gm * inv_c_sq * inv_r3
        rad_term = 4.0 * gm * inv_r - v2
        vel_term = 4.0 * r_dot_v

        acc_g[i, 0] += pre * (rad_term * rx + vel_term * vx)
        acc_g[i, 1] += pre * (rad_term * ry + vel_term * vy)
        acc_g[i, 2] += pre * (rad_term * rz + vel_term * vz)


@njit(fastmath=True)
def compute_contact_rayleigh_single(
    pos, vel, acc_c, masses, sqrt_masses, inv_masses, alive, grid_head, grid_next,
    min_dist, k_contact, damp_prefactor, tang_ratio, hash_size, hash_mask, skip_zero
):
    n = pos.shape[0]
    min_dist_sq = min_dist * min_dist
    inv_cell = 1.0 / min_dist
    build_spatial_grid(pos, alive, grid_head, grid_next, inv_cell, hash_size, hash_mask, skip_zero)

    for i in range(n):
        acc_c[i, 0] = 0.0
        acc_c[i, 1] = 0.0
        acc_c[i, 2] = 0.0

    pot_contact = 0.0
    start_i = 1 if skip_zero else 0

    for i in range(start_i, n):
        if alive[i] == 0:
            continue
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        mi = masses[i]
        sq_mi = sqrt_masses[i]
        inv_mi = inv_masses[i]

        base_cx = int(floor(px * inv_cell))
        base_cy = int(floor(py * inv_cell))
        base_cz = int(floor(pz * inv_cell))

        for dx_c in range(-1, 2):
            cx = base_cx + dx_c
            hx = cx * 73856093
            for dy_c in range(-1, 2):
                cy = base_cy + dy_c
                hxy = hx ^ (cy * 19349663)
                for dz_c in range(-1, 2):
                    cz = base_cz + dz_c
                    h = (hxy ^ (cz * 83492791)) & hash_mask

                    j = grid_head[h]
                    while j != -1:
                        if j > i and alive[j] == 1:
                            rx = px - pos[j, 0]
                            ry = py - pos[j, 1]
                            rz = pz - pos[j, 2]
                            dist_sq = rx * rx + ry * ry + rz * rz

                            if 0.0 < dist_sq < min_dist_sq:
                                dist = sqrt(dist_sq)
                                inv_d = 1.0 / dist
                                nx = rx * inv_d
                                ny = ry * inv_d
                                nz = rz * inv_d

                                overlap = min_dist - dist
                                pot_contact += 0.5 * k_contact * overlap * overlap

                                dvx = vx - vel[j, 0]
                                dvy = vy - vel[j, 1]
                                dvz = vz - vel[j, 2]
                                v_rel_n = dvx * nx + dvy * ny + dvz * nz

                                mj = masses[j]
                                inv_mj = inv_masses[j]
                                gamma_n = damp_prefactor * (sq_mi * sqrt_masses[j]) / sqrt(mi + mj)

                                f_normal = k_contact * overlap - gamma_n * v_rel_n
                                if f_normal > 0.0:
                                    gamma_t = tang_ratio * gamma_n
                                    v_rel_tx = dvx - v_rel_n * nx
                                    v_rel_ty = dvy - v_rel_n * ny
                                    v_rel_tz = dvz - v_rel_n * nz

                                    fx = f_normal * nx - gamma_t * v_rel_tx
                                    fy = f_normal * ny - gamma_t * v_rel_ty
                                    fz = f_normal * nz - gamma_t * v_rel_tz

                                    acc_c[i, 0] += fx * inv_mi
                                    acc_c[i, 1] += fy * inv_mi
                                    acc_c[i, 2] += fz * inv_mi

                                    acc_c[j, 0] -= fx * inv_mj
                                    acc_c[j, 1] -= fy * inv_mj
                                    acc_c[j, 2] -= fz * inv_mj

                        j = grid_next[j]

    return pot_contact


@njit(parallel=True, fastmath=True)
def compute_contact_rayleigh_parallel(
    pos, vel, acc_c, pot_arr, masses, sqrt_masses, inv_masses, alive, grid_head, grid_next,
    min_dist, k_contact, damp_prefactor, tang_ratio, hash_size, hash_mask, skip_zero
):
    n = pos.shape[0]
    min_dist_sq = min_dist * min_dist
    inv_cell = 1.0 / min_dist
    build_spatial_grid(pos, alive, grid_head, grid_next, inv_cell, hash_size, hash_mask, skip_zero)

    for i in prange(n):
        if alive[i] == 0 or (skip_zero and i == 0):
            acc_c[i, 0] = 0.0
            acc_c[i, 1] = 0.0
            acc_c[i, 2] = 0.0
            pot_arr[i] = 0.0
            continue

        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        mi = masses[i]
        sq_mi = sqrt_masses[i]
        inv_mi = inv_masses[i]

        ax = 0.0
        ay = 0.0
        az = 0.0
        local_pot = 0.0

        base_cx = int(floor(px * inv_cell))
        base_cy = int(floor(py * inv_cell))
        base_cz = int(floor(pz * inv_cell))

        for dx_c in range(-1, 2):
            cx = base_cx + dx_c
            hx = cx * 73856093
            for dy_c in range(-1, 2):
                cy = base_cy + dy_c
                hxy = hx ^ (cy * 19349663)
                for dz_c in range(-1, 2):
                    cz = base_cz + dz_c
                    h = (hxy ^ (cz * 83492791)) & hash_mask

                    j = grid_head[h]
                    while j != -1:
                        if j != i and alive[j] == 1:
                            rx = px - pos[j, 0]
                            ry = py - pos[j, 1]
                            rz = pz - pos[j, 2]
                            dist_sq = rx * rx + ry * ry + rz * rz

                            if 0.0 < dist_sq < min_dist_sq:
                                dist = sqrt(dist_sq)
                                inv_d = 1.0 / dist
                                nx = rx * inv_d
                                ny = ry * inv_d
                                nz = rz * inv_d

                                overlap = min_dist - dist
                                local_pot += 0.25 * k_contact * overlap * overlap

                                dvx = vx - vel[j, 0]
                                dvy = vy - vel[j, 1]
                                dvz = vz - vel[j, 2]
                                v_rel_n = dvx * nx + dvy * ny + dvz * nz
                                gamma_n = damp_prefactor * (sq_mi * sqrt_masses[j]) / sqrt(mi + masses[j])

                                f_normal = k_contact * overlap - gamma_n * v_rel_n
                                if f_normal > 0.0:
                                    gamma_t = tang_ratio * gamma_n
                                    v_rel_tx = dvx - v_rel_n * nx
                                    v_rel_ty = dvy - v_rel_n * ny
                                    v_rel_tz = dvz - v_rel_n * nz

                                    ax += (f_normal * nx - gamma_t * v_rel_tx) * inv_mi
                                    ay += (f_normal * ny - gamma_t * v_rel_ty) * inv_mi
                                    az += (f_normal * nz - gamma_t * v_rel_tz) * inv_mi

                        j = grid_next[j]

        acc_c[i, 0] = ax
        acc_c[i, 1] = ay
        acc_c[i, 2] = az
        pot_arr[i] = local_pot

    pot_contact = 0.0
    for i in range(n):
        pot_contact += pot_arr[i]
    return pot_contact


@njit(fastmath=True)
def compute_gravity_single(pos, acc_g, masses, alive, G_const, eps_sq):
    n = pos.shape[0]
    for i in range(n):
        acc_g[i, 0] = 0.0
        acc_g[i, 1] = 0.0
        acc_g[i, 2] = 0.0

    pot_grav = 0.0
    for i in range(n):
        if alive[i] == 0:
            continue
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        mi = masses[i]
        ax = acc_g[i, 0]
        ay = acc_g[i, 1]
        az = acc_g[i, 2]

        for j in range(i + 1, n):
            if alive[j] == 0:
                continue
            dx = pos[j, 0] - px
            dy = pos[j, 1] - py
            dz = pos[j, 2] - pz
            d2 = dx * dx + dy * dy + dz * dz + eps_sq
            mj = masses[j]

            inv_dist = 1.0 / sqrt(d2)
            g_inv_r = G_const * inv_dist
            g_over_r3 = g_inv_r * inv_dist * inv_dist
            fx = dx * g_over_r3
            fy = dy * g_over_r3
            fz = dz * g_over_r3

            ax += fx * mj
            ay += fy * mj
            az += fz * mj

            acc_g[j, 0] -= fx * mi
            acc_g[j, 1] -= fy * mi
            acc_g[j, 2] -= fz * mi

            pot_grav -= g_inv_r * mi * mj

        acc_g[i, 0] = ax
        acc_g[i, 1] = ay
        acc_g[i, 2] = az

    return pot_grav


@njit(parallel=True, fastmath=True)
def compute_gravity_soa_parallel(pos, px_arr, py_arr, pz_arr, acc_g, pot_arr, masses, alive, G_const, eps_sq, start_i, end_i):
    n = pos.shape[0]
    if start_i >= end_i:
        return 0.0

    for k in prange(n):
        px_arr[k] = pos[k, 0]
        py_arr[k] = pos[k, 1]
        pz_arr[k] = pos[k, 2]

    for i in prange(start_i, end_i):
        if alive[i] == 0:
            acc_g[i, 0] = 0.0
            acc_g[i, 1] = 0.0
            acc_g[i, 2] = 0.0
            pot_arr[i] = 0.0
            continue

        px = px_arr[i]
        py = py_arr[i]
        pz = pz_arr[i]
        mi = masses[i]
        ax = 0.0
        ay = 0.0
        az = 0.0
        local_pot = 0.0

        for j in range(n):
            if j == i or alive[j] == 0:
                continue
            dx = px_arr[j] - px
            dy = py_arr[j] - py
            dz = pz_arr[j] - pz
            d2 = dx * dx + dy * dy + dz * dz + eps_sq
            mj = masses[j]

            inv_dist = 1.0 / sqrt(d2)
            g_inv_r = G_const * inv_dist
            factor = g_inv_r * mj * inv_dist * inv_dist

            ax += dx * factor
            ay += dy * factor
            az += dz * factor
            local_pot -= 0.5 * g_inv_r * mi * mj

        acc_g[i, 0] = ax
        acc_g[i, 1] = ay
        acc_g[i, 2] = az
        pot_arr[i] = local_pot

    total_pot = 0.0
    for i in range(start_i, end_i):
        total_pot += pot_arr[i]
    return total_pot


@njit(parallel=True, fastmath=True)
def measure_core_rpm_parallel(pos, vel, masses, com_x, com_y, com_z, r_planet_est):
    """Multi-threaded read-only measurement of the accreting core's instantaneous RPM."""
    n = pos.shape[0]
    r_outer_sq = (1.25 * r_planet_est) ** 2

    core_mass = 0.0
    core_count = 0
    cx = 0.0
    cy = 0.0
    cz = 0.0
    vx_c = 0.0
    vy_c = 0.0
    vz_c = 0.0

    for i in prange(n):
        m = masses[i]
        if m <= 0.0:
            continue
        dx = pos[i, 0] - com_x
        dy = pos[i, 1] - com_y
        dz = pos[i, 2] - com_z
        if dx * dx + dy * dy + dz * dz <= r_outer_sq:
            core_mass += m
            core_count += 1
            cx += pos[i, 0] * m
            cy += pos[i, 1] * m
            cz += pos[i, 2] * m
            vx_c += vel[i, 0] * m
            vy_c += vel[i, 1] * m
            vz_c += vel[i, 2] * m

    if core_count < 8 or core_mass <= 0.0:
        return 0.0

    cx /= core_mass
    cy /= core_mass
    cz /= core_mass
    vx_c /= core_mass
    vy_c /= core_mass
    vz_c /= core_mass

    lx = 0.0
    ly = 0.0
    lz = 0.0
    for i in prange(n):
        m = masses[i]
        if m <= 0.0:
            continue
        rx = pos[i, 0] - cx
        ry = pos[i, 1] - cy
        rz = pos[i, 2] - cz
        if rx * rx + ry * ry + rz * rz <= r_outer_sq:
            dvx = vel[i, 0] - vx_c
            dvy = vel[i, 1] - vy_c
            dvz = vel[i, 2] - vz_c
            lx += m * (ry * dvz - rz * dvy)
            ly += m * (rz * dvx - rx * dvz)
            lz += m * (rx * dvy - ry * dvx)

    l_mag = sqrt(lx * lx + ly * ly + lz * lz)
    if l_mag <= 1e-9:
        return 0.0

    ux = lx / l_mag
    uy = ly / l_mag
    uz = lz / l_mag

    inertia = 0.0
    for i in prange(n):
        m = masses[i]
        if m <= 0.0:
            continue
        rx = pos[i, 0] - cx
        ry = pos[i, 1] - cy
        rz = pos[i, 2] - cz
        r_sq = rx * rx + ry * ry + rz * rz
        if r_sq <= r_outer_sq:
            r_dot_u = rx * ux + ry * uy + rz * uz
            r_perp_sq = r_sq - r_dot_u * r_dot_u
            if r_perp_sq > 0.0:
                inertia += m * r_perp_sq

    if inertia <= 1e-9:
        return 0.0

    return (l_mag / inertia) * SIM_OMEGA_TO_RPM


@njit(parallel=True, fastmath=True)
def record_frame_telemetry_numba(
    pos, vel, masses, alive, total_mass, pot_energy, r_planet_est,
    star_radius_val, use_sink_star, frame_idx,
    recorded_pos, recorded_com, recorded_rpm, recorded_energy, recorded_ke, recorded_pe,
    recorded_ang_mom, recorded_lin_mom, recorded_star_pos, recorded_star_radius,
    recorded_star_mass_pct, recorded_absorbed
):
    """20-thread parallel SIMD telemetry & float32 position packer running asynchronously on CPU."""
    n = pos.shape[0]
    cx = 0.0
    cy = 0.0
    cz = 0.0
    px_tot = 0.0
    py_tot = 0.0
    pz_tot = 0.0
    lx_tot = 0.0
    ly_tot = 0.0
    lz_tot = 0.0
    kin_energy = 0.0
    dead_count = 0

    for i in prange(n):
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        m = masses[i]

        recorded_pos[frame_idx, i, 0] = np.float32(px)
        recorded_pos[frame_idx, i, 1] = np.float32(py)
        recorded_pos[frame_idx, i, 2] = np.float32(pz)

        if alive[i] == 0:
            dead_count += 1
            continue

        cx += px * m
        cy += py * m
        cz += pz * m

        mvx = m * vx
        mvy = m * vy
        mvz = m * vz
        px_tot += mvx
        py_tot += mvy
        pz_tot += mvz

        lx_tot += py * mvz - pz * mvy
        ly_tot += pz * mvx - px * mvz
        lz_tot += px * mvy - py * mvx

        kin_energy += 0.5 * m * (vx * vx + vy * vy + vz * vz)

    com_x = cx / total_mass
    com_y = cy / total_mass
    com_z = cz / total_mass
    vcom_x = px_tot / total_mass
    vcom_y = py_tot / total_mass
    vcom_z = pz_tot / total_mass

    lx_int = lx_tot - total_mass * (com_y * vcom_z - com_z * vcom_y)
    ly_int = ly_tot - total_mass * (com_z * vcom_x - com_x * vcom_z)
    lz_int = lz_tot - total_mass * (com_x * vcom_y - com_y * vcom_x)

    recorded_com[frame_idx, 0] = np.float32(com_x)
    recorded_com[frame_idx, 1] = np.float32(com_y)
    recorded_com[frame_idx, 2] = np.float32(com_z)
    recorded_ke[frame_idx] = kin_energy
    recorded_pe[frame_idx] = pot_energy
    recorded_energy[frame_idx] = kin_energy + pot_energy
    recorded_ang_mom[frame_idx] = sqrt(lx_int * lx_int + ly_int * ly_int + lz_int * lz_int)
    recorded_lin_mom[frame_idx] = sqrt(px_tot * px_tot + py_tot * py_tot + pz_tot * pz_tot)
    recorded_absorbed[frame_idx] = dead_count

    if use_sink_star:
        recorded_star_pos[frame_idx, 0] = np.float32(pos[0, 0])
        recorded_star_pos[frame_idx, 1] = np.float32(pos[0, 1])
        recorded_star_pos[frame_idx, 2] = np.float32(pos[0, 2])
        recorded_star_radius[frame_idx] = np.float32(star_radius_val)
        recorded_star_mass_pct[frame_idx] = np.float32(100.0 * masses[0] / total_mass)
        recorded_rpm[frame_idx] = np.float32(0.0)
    else:
        recorded_star_pos[frame_idx, 0] = np.float32(0.0)
        recorded_star_pos[frame_idx, 1] = np.float32(0.0)
        recorded_star_pos[frame_idx, 2] = np.float32(0.0)
        recorded_star_radius[frame_idx] = np.float32(0.0)
        recorded_star_mass_pct[frame_idx] = np.float32(0.0)
        recorded_rpm[frame_idx] = np.float32(
            measure_core_rpm_parallel(pos, vel, masses, com_x, com_y, com_z, r_planet_est)
        )


# ==============================================================================
# PHASE 1B: 100% GPU-RESIDENT MORTON Z-ORDER LBVH BARNES-HUT O(N log N) ENGINE
# ==============================================================================

CUDA_OCTREE_SOURCE = r"""
// ------------------------------------------------------------------------------
// 1. Parallel Bounding Box Reduction (Block Shared-Memory Min/Max -> Global Atomic)
// ------------------------------------------------------------------------------
__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;
    while (val < __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

extern "C" __global__
void compute_bbox_kernel(
    const double* __restrict__ pos,
    float* __restrict__ bbox, // [min_x, min_y, min_z, max_x, max_y, max_z]
    int n
) {
    __shared__ float s_min_x[256], s_min_y[256], s_min_z[256];
    __shared__ float s_max_x[256], s_max_y[256], s_max_z[256];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    float lx = 1e30f, ly = 1e30f, lz = 1e30f;
    float hx = -1e30f, hy = -1e30f, hz = -1e30f;

    if (i < n) {
        lx = hx = (float)pos[i * 3 + 0];
        ly = hy = (float)pos[i * 3 + 1];
        lz = hz = (float)pos[i * 3 + 2];
    }

    s_min_x[tid] = lx; s_min_y[tid] = ly; s_min_z[tid] = lz;
    s_max_x[tid] = hx; s_max_y[tid] = hy; s_max_z[tid] = hz;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_min_x[tid] = fminf(s_min_x[tid], s_min_x[tid + s]);
            s_min_y[tid] = fminf(s_min_y[tid], s_min_y[tid + s]);
            s_min_z[tid] = fminf(s_min_z[tid], s_min_z[tid + s]);
            s_max_x[tid] = fmaxf(s_max_x[tid], s_max_x[tid + s]);
            s_max_y[tid] = fmaxf(s_max_y[tid], s_max_y[tid + s]);
            s_max_z[tid] = fmaxf(s_max_z[tid], s_max_z[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMinFloat(&bbox[0], s_min_x[0]);
        atomicMinFloat(&bbox[1], s_min_y[0]);
        atomicMinFloat(&bbox[2], s_min_z[0]);
        atomicMaxFloat(&bbox[3], s_max_x[0]);
        atomicMaxFloat(&bbox[4], s_max_y[0]);
        atomicMaxFloat(&bbox[5], s_max_z[0]);
    }
}

// ------------------------------------------------------------------------------
// 2. 64-bit Morton Z-Order Curve Encoding (21 bits per axis = 63-bit key)
// ------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long expand_bits_21(unsigned int v) {
    unsigned long long x = v & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

extern "C" __global__
void compute_morton_codes_kernel(
    const double* __restrict__ pos,
    const float* __restrict__ bbox,
    unsigned long long* __restrict__ morton_codes,
    int* __restrict__ indices,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float min_x = bbox[0], min_y = bbox[1], min_z = bbox[2];
    float span_x = bbox[3] - min_x;
    float span_y = bbox[4] - min_y;
    float span_z = bbox[5] - min_z;
    float max_span = fmaxf(fmaxf(span_x, span_y), fmaxf(span_z, 1e-3f));
    float inv_span = 2097151.0f / max_span;

    float nx = fminf(fmaxf(((float)pos[i * 3 + 0] - min_x) * inv_span, 0.0f), 2097151.0f);
    float ny = fminf(fmaxf(((float)pos[i * 3 + 1] - min_y) * inv_span, 0.0f), 2097151.0f);
    float nz = fminf(fmaxf(((float)pos[i * 3 + 2] - min_z) * inv_span, 0.0f), 2097151.0f);

    unsigned long long xx = expand_bits_21((unsigned int)nx);
    unsigned long long yy = expand_bits_21((unsigned int)ny);
    unsigned long long zz = expand_bits_21((unsigned int)nz);

    morton_codes[i] = (xx << 2) | (yy << 1) | zz;
    indices[i] = i;
}

// ------------------------------------------------------------------------------
// 3. Karras (2012) O(N) Parallel Binary Radix Tree Construction
//    Internal nodes: [0 .. n-2], Leaf nodes: [n-1 .. 2n-2]
// ------------------------------------------------------------------------------
__device__ __forceinline__ int delta_morton(
    const unsigned long long* __restrict__ codes, int n, int i, int j
) {
    if (j < 0 || j >= n) return -1;
    unsigned long long ci = codes[i];
    unsigned long long cj = codes[j];
    if (ci == cj) {
        return 64 + __clz((unsigned int)(i ^ j));
    }
    return __clzll(ci ^ cj);
}

extern "C" __global__
void build_radix_tree_kernel(
    const unsigned long long* __restrict__ sorted_codes,
    int* __restrict__ left_child,
    int* __restrict__ right_child,
    int* __restrict__ parent,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    int d_plus = delta_morton(sorted_codes, n, i, i + 1);
    int d_minus = delta_morton(sorted_codes, n, i, i - 1);
    int d = (d_plus > d_minus) ? 1 : -1;

    int delta_min = delta_morton(sorted_codes, n, i, i - d);
    int l_max = 2;
    while (delta_morton(sorted_codes, n, i, i + l_max * d) > delta_min) {
        l_max <<= 1;
    }

    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (delta_morton(sorted_codes, n, i, i + (l + t) * d) > delta_min) {
            l += t;
        }
    }
    int j = i + l * d;

    int delta_node = delta_morton(sorted_codes, n, i, j);
    int s = 0;
    int step = l;
    do {
        step = (step + 1) >> 1;
        if (delta_morton(sorted_codes, n, i, i + (s + step) * d) > delta_node) {
            s += step;
        }
    } while (step > 1);

    int gamma = i + s * d + min(d, 0);
    int left = (min(i, j) == gamma) ? (n - 1 + gamma) : gamma;
    int right = (max(i, j) == gamma + 1) ? (n - 1 + gamma + 1) : (gamma + 1);

    left_child[i] = left;
    right_child[i] = right;
    parent[left] = i;
    parent[right] = i;
    if (i == 0) {
        parent[0] = -1;
    }
}

// ------------------------------------------------------------------------------
// 4. Bottom-Up Atomic Multipole (Center-of-Mass + Exact 3D AABB) Aggregation
// ------------------------------------------------------------------------------
extern "C" __global__
void aggregate_octree_nodes_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ masses,
    const int* __restrict__ sorted_indices,
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const int* __restrict__ parent,
    int* __restrict__ atomic_visits,
    float4* __restrict__ node_com_mass, // (cx, cy, cz, total_mass)
    float4* __restrict__ node_min,      // (min_x, min_y, min_z, 0)
    float4* __restrict__ node_max,      // (max_x, max_y, max_z, 0)
    float* __restrict__ node_size_sq,   // exact 3D bounding box diagonal squared
    int n
) {
    int leaf_local = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf_local >= n) return;

    int p_idx = sorted_indices[leaf_local];
    int curr_node = (n - 1) + leaf_local;

    float px = (float)pos[p_idx * 3 + 0];
    float py = (float)pos[p_idx * 3 + 1];
    float pz = (float)pos[p_idx * 3 + 2];
    float mass = (float)masses[p_idx];

    node_com_mass[curr_node] = make_float4(px, py, pz, mass);
    node_min[curr_node] = make_float4(px, py, pz, 0.0f);
    node_max[curr_node] = make_float4(px, py, pz, 0.0f);
    node_size_sq[curr_node] = 0.0f;
    __threadfence();

    int p = parent[curr_node];
    while (p != -1) {
        int prev = atomicAdd(&atomic_visits[p], 1);
        if (prev == 0) {
            return;
        }
        __threadfence();

        int lc = left_child[p];
        int rc = right_child[p];
        float4 l_cm = node_com_mass[lc];
        float4 r_cm = node_com_mass[rc];
        float4 l_min = node_min[lc];
        float4 r_min = node_min[rc];
        float4 l_max = node_max[lc];
        float4 r_max = node_max[rc];

        float tot_m = l_cm.w + r_cm.w;
        float inv_m = (tot_m > 0.0f) ? (1.0f / tot_m) : 0.0f;
        float nx = (l_cm.x * l_cm.w + r_cm.x * r_cm.w) * inv_m;
        float ny = (l_cm.y * l_cm.w + r_cm.y * r_cm.w) * inv_m;
        float nz = (l_cm.z * l_cm.w + r_cm.z * r_cm.w) * inv_m;

        float bmin_x = fminf(l_min.x, r_min.x);
        float bmin_y = fminf(l_min.y, r_min.y);
        float bmin_z = fminf(l_min.z, r_min.z);
        float bmax_x = fmaxf(l_max.x, r_max.x);
        float bmax_y = fmaxf(l_max.y, r_max.y);
        float bmax_z = fmaxf(l_max.z, r_max.z);

        float sx = bmax_x - bmin_x;
        float sy = bmax_y - bmin_y;
        float sz = bmax_z - bmin_z;

        node_com_mass[p] = make_float4(nx, ny, nz, tot_m);
        node_min[p] = make_float4(bmin_x, bmin_y, bmin_z, 0.0f);
        node_max[p] = make_float4(bmax_x, bmax_y, bmax_z, 0.0f);
        node_size_sq[p] = sx * sx + sy * sy + sz * sz;
        __threadfence();

        curr_node = p;
        p = parent[curr_node];
    }
}

// ------------------------------------------------------------------------------
// 5. Stack-Based Plummer-Softened Barnes-Hut Gravity Traversal in Morton Order
// ------------------------------------------------------------------------------
extern "C" __global__
void barnes_hut_gravity_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ masses,
    const int* __restrict__ alive,
    const int* __restrict__ sorted_indices,
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const float4* __restrict__ node_com_mass,
    const float* __restrict__ node_size_sq,
    double* __restrict__ acc_g,
    double* __restrict__ pot_arr,
    int n,
    double G_const,
    float inv_theta_sq,
    float eps_sq
) {
    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid_global >= n) return;

    int i = sorted_indices[tid_global];
    if (alive[i] == 0) {
        acc_g[i * 3 + 0] = 0.0;
        acc_g[i * 3 + 1] = 0.0;
        acc_g[i * 3 + 2] = 0.0;
        pot_arr[i] = 0.0;
        return;
    }

    float px = (float)pos[i * 3 + 0];
    float py = (float)pos[i * 3 + 1];
    float pz = (float)pos[i * 3 + 2];
    double mi = masses[i];
    float g_f = (float)G_const;

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;
    double local_pot = 0.0;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0; // Root internal node

    int leaf_offset = n - 1;

    while (sp > 0) {
        int node = stack[--sp];
        float4 cm = node_com_mass[node];
        if (cm.w <= 0.0f) continue;

        float dx = cm.x - px;
        float dy = cm.y - py;
        float dz = cm.z - pz;
        float dist_sq = dx * dx + dy * dy + dz * dz;

        if (node >= leaf_offset) {
            int j = sorted_indices[node - leaf_offset];
            if (j != i) {
                float d2 = dist_sq + eps_sq;
                float inv_dist = rsqrtf(d2);
                float g_inv_r = g_f * cm.w * inv_dist;
                float factor = g_inv_r * inv_dist * inv_dist;
                ax += (double)(dx * factor);
                ay += (double)(dy * factor);
                az += (double)(dz * factor);
                local_pot -= 0.5 * (double)g_inv_r * mi;
            }
        } else {
            if (node_size_sq[node] > 0.0f && node_size_sq[node] * inv_theta_sq < dist_sq) {
                float d2 = dist_sq + eps_sq;
                float inv_dist = rsqrtf(d2);
                float g_inv_r = g_f * cm.w * inv_dist;
                float factor = g_inv_r * inv_dist * inv_dist;
                ax += (double)(dx * factor);
                ay += (double)(dy * factor);
                az += (double)(dz * factor);
                local_pot -= 0.5 * (double)g_inv_r * mi;
            } else {
                int lc = left_child[node];
                int rc = right_child[node];
                if (sp < 62) {
                    stack[sp++] = lc;
                    stack[sp++] = rc;
                }
            }
        }
    }

    acc_g[i * 3 + 0] = ax;
    acc_g[i * 3 + 1] = ay;
    acc_g[i * 3 + 2] = az;
    pot_arr[i] = local_pot;
}

// ------------------------------------------------------------------------------
// 5b. 1st-Order Post-Newtonian (1PN) Relativistic Gravity Correction from Star
// ------------------------------------------------------------------------------
extern "C" __global__
void add_1pn_star_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ vel,
    const double* __restrict__ masses,
    const int* __restrict__ alive,
    double* __restrict__ acc_g,
    int n,
    double G_const,
    double inv_c_sq,
    double eps_sq
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= 0 || i >= n || alive[i] == 0) return;

    double rx = pos[i * 3 + 0] - pos[0];
    double ry = pos[i * 3 + 1] - pos[1];
    double rz = pos[i * 3 + 2] - pos[2];
    double r2 = rx * rx + ry * ry + rz * rz + eps_sq;
    double r = sqrt(r2);
    double inv_r = 1.0 / r;
    double inv_r3 = inv_r * inv_r * inv_r;

    double vx = vel[i * 3 + 0] - vel[0];
    double vy = vel[i * 3 + 1] - vel[1];
    double vz = vel[i * 3 + 2] - vel[2];
    double v2 = vx * vx + vy * vy + vz * vz;
    double r_dot_v = rx * vx + ry * vy + rz * vz;

    double gm = G_const * masses[0];
    double pre = gm * inv_c_sq * inv_r3;
    double rad_term = 4.0 * gm * inv_r - v2;
    double vel_term = 4.0 * r_dot_v;

    acc_g[i * 3 + 0] += pre * (rad_term * rx + vel_term * vx);
    acc_g[i * 3 + 1] += pre * (rad_term * ry + vel_term * vy);
    acc_g[i * 3 + 2] += pre * (rad_term * rz + vel_term * vz);
}

// ------------------------------------------------------------------------------
// 6. Sink-Particle Accretion (Atomic Mass, Momentum & CoM Conservation)
// ------------------------------------------------------------------------------
extern "C" __global__
void sink_accrete_kernel(
    const double* __restrict__ pos,
    double* __restrict__ vel,
    double* __restrict__ masses,
    double* __restrict__ sqrt_masses,
    double* __restrict__ inv_masses,
    int* __restrict__ alive,
    double* __restrict__ star_radius,
    double* __restrict__ sink_accum, // [dm, dpx, dpy, dpz, drx, dry, drz]
    int n,
    double part_radius
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= 0 || i >= n) return;
    if (alive[i] == 0) return;

    double sx = pos[0];
    double sy = pos[1];
    double sz = pos[2];
    double capture_r = star_radius[0] + part_radius;
    double capture_r_sq = capture_r * capture_r;

    double px = pos[i * 3 + 0];
    double py = pos[i * 3 + 1];
    double pz = pos[i * 3 + 2];
    double dx = px - sx;
    double dy = py - sy;
    double dz = pz - sz;

    if (dx * dx + dy * dy + dz * dz <= capture_r_sq) {
        double mi = masses[i];
        double vx = vel[i * 3 + 0];
        double vy = vel[i * 3 + 1];
        double vz = vel[i * 3 + 2];

        atomicAdd(&sink_accum[0], mi);
        atomicAdd(&sink_accum[1], mi * vx);
        atomicAdd(&sink_accum[2], mi * vy);
        atomicAdd(&sink_accum[3], mi * vz);
        atomicAdd(&sink_accum[4], mi * px);
        atomicAdd(&sink_accum[5], mi * py);
        atomicAdd(&sink_accum[6], mi * pz);

        alive[i] = 0;
        masses[i] = 0.0;
        sqrt_masses[i] = 0.0;
        inv_masses[i] = 0.0;
        vel[i * 3 + 0] = 0.0;
        vel[i * 3 + 1] = 0.0;
        vel[i * 3 + 2] = 0.0;
    }
}

extern "C" __global__
void apply_sink_accretion_kernel(
    double* __restrict__ pos,
    double* __restrict__ vel,
    double* __restrict__ masses,
    double* __restrict__ sqrt_masses,
    double* __restrict__ inv_masses,
    double* __restrict__ star_radius,
    double* __restrict__ sink_accum,
    double star_m0,
    double star_r0
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    double dm = sink_accum[0];
    if (dm > 0.0) {
        double m_old = masses[0];
        double m_new = m_old + dm;
        double inv_m = 1.0 / m_new;

        pos[0] = (m_old * pos[0] + sink_accum[4]) * inv_m;
        pos[1] = (m_old * pos[1] + sink_accum[5]) * inv_m;
        pos[2] = (m_old * pos[2] + sink_accum[6]) * inv_m;

        vel[0] = (m_old * vel[0] + sink_accum[1]) * inv_m;
        vel[1] = (m_old * vel[1] + sink_accum[2]) * inv_m;
        vel[2] = (m_old * vel[2] + sink_accum[3]) * inv_m;

        masses[0] = m_new;
        sqrt_masses[0] = sqrt(m_new);
        inv_masses[0] = inv_m;
        star_radius[0] = star_r0 * cbrt(m_new / star_m0);

        for (int k = 0; k < 7; ++k) {
            sink_accum[k] = 0.0;
        }
    }
}

extern "C" __global__
void park_dead_particles_kernel(
    double* __restrict__ pos,
    const int* __restrict__ alive,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= 0 || i >= n) return;
    if (alive[i] == 0) {
        pos[i * 3 + 0] = pos[0];
        pos[i * 3 + 1] = pos[1];
        pos[i * 3 + 2] = pos[2];
    }
}

// ------------------------------------------------------------------------------
// 7. Spatial Hash Grid Contact + Normal & Tangential Rayleigh Damping + Verlet Kicks
// ------------------------------------------------------------------------------
extern "C" __global__
void clear_grid_kernel(int* __restrict__ grid_head, int hash_size) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < hash_size) {
        grid_head[k] = -1;
    }
}

extern "C" __global__
void build_grid_kernel(
    const double* __restrict__ pos,
    const int* __restrict__ alive,
    int* __restrict__ grid_head,
    int* __restrict__ grid_next,
    int n,
    double inv_cell,
    int hash_mask,
    int skip_zero
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (alive[i] == 0 || (skip_zero && i == 0)) {
        grid_next[i] = -1;
        return;
    }

    int cx = (int)floor(pos[i * 3 + 0] * inv_cell);
    int cy = (int)floor(pos[i * 3 + 1] * inv_cell);
    int cz = (int)floor(pos[i * 3 + 2] * inv_cell);
    unsigned int ux = (unsigned int)cx * 73856093u;
    unsigned int uy = (unsigned int)cy * 19349663u;
    unsigned int uz = (unsigned int)cz * 83492791u;
    int h = (int)((ux ^ uy ^ uz) & (unsigned int)hash_mask);
    grid_next[i] = atomicExch(&grid_head[h], i);
}

extern "C" __global__
void contact_rayleigh_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ vel,
    double* __restrict__ acc_c,
    double* __restrict__ pot_arr,
    const double* __restrict__ masses,
    const double* __restrict__ sqrt_masses,
    const double* __restrict__ inv_masses,
    const int* __restrict__ alive,
    const int* __restrict__ grid_head,
    const int* __restrict__ grid_next,
    int n,
    double min_dist,
    double k_contact,
    double damp_prefactor,
    double tang_ratio,
    int hash_mask,
    int skip_zero
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (alive[i] == 0 || (skip_zero && i == 0)) {
        acc_c[i * 3 + 0] = 0.0;
        acc_c[i * 3 + 1] = 0.0;
        acc_c[i * 3 + 2] = 0.0;
        pot_arr[i] = 0.0;
        return;
    }

    double min_dist_sq = min_dist * min_dist;
    double inv_cell = 1.0 / min_dist;

    double px = pos[i * 3 + 0];
    double py = pos[i * 3 + 1];
    double pz = pos[i * 3 + 2];
    double vx = vel[i * 3 + 0];
    double vy = vel[i * 3 + 1];
    double vz = vel[i * 3 + 2];
    double mi = masses[i];
    double sq_mi = sqrt_masses[i];
    double inv_mi = inv_masses[i];

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;
    double local_pot = 0.0;

    int base_cx = (int)floor(px * inv_cell);
    int base_cy = (int)floor(py * inv_cell);
    int base_cz = (int)floor(pz * inv_cell);

    for (int dx_c = -1; dx_c <= 1; ++dx_c) {
        unsigned int hx = (unsigned int)(base_cx + dx_c) * 73856093u;
        for (int dy_c = -1; dy_c <= 1; ++dy_c) {
            unsigned int hxy = hx ^ ((unsigned int)(base_cy + dy_c) * 19349663u);
            for (int dz_c = -1; dz_c <= 1; ++dz_c) {
                int h = (int)((hxy ^ ((unsigned int)(base_cz + dz_c) * 83492791u)) & (unsigned int)hash_mask);
                int j = grid_head[h];
                while (j != -1) {
                    if (j != i && alive[j] == 1) {
                        double rx = px - pos[j * 3 + 0];
                        double ry = py - pos[j * 3 + 1];
                        double rz = pz - pos[j * 3 + 2];
                        double dist_sq = rx * rx + ry * ry + rz * rz;

                        if (dist_sq > 0.0 && dist_sq < min_dist_sq) {
                            double dist = sqrt(dist_sq);
                            double inv_d = 1.0 / dist;
                            double nx = rx * inv_d;
                            double ny = ry * inv_d;
                            double nz = rz * inv_d;

                            double overlap = min_dist - dist;
                            local_pot += 0.25 * k_contact * overlap * overlap;

                            double dvx = vx - vel[j * 3 + 0];
                            double dvy = vy - vel[j * 3 + 1];
                            double dvz = vz - vel[j * 3 + 2];
                            double v_rel_n = dvx * nx + dvy * ny + dvz * nz;
                            double gamma_n = damp_prefactor * (sq_mi * sqrt_masses[j]) / sqrt(mi + masses[j]);

                            double f_normal = k_contact * overlap - gamma_n * v_rel_n;
                            if (f_normal > 0.0) {
                                double gamma_t = tang_ratio * gamma_n;
                                double v_rel_tx = dvx - v_rel_n * nx;
                                double v_rel_ty = dvy - v_rel_n * ny;
                                double v_rel_tz = dvz - v_rel_n * nz;

                                ax += (f_normal * nx - gamma_t * v_rel_tx) * inv_mi;
                                ay += (f_normal * ny - gamma_t * v_rel_ty) * inv_mi;
                                az += (f_normal * nz - gamma_t * v_rel_tz) * inv_mi;
                            }
                        }
                    }
                    j = grid_next[j];
                }
            }
        }
    }

    acc_c[i * 3 + 0] = ax;
    acc_c[i * 3 + 1] = ay;
    acc_c[i * 3 + 2] = az;
    pot_arr[i] = local_pot;
}

extern "C" __global__
void half_kick_kernel(
    double* __restrict__ vel,
    const double* __restrict__ acc,
    const int* __restrict__ alive,
    double half_dt,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && alive[i] == 1) {
        vel[i * 3 + 0] += acc[i * 3 + 0] * half_dt;
        vel[i * 3 + 1] += acc[i * 3 + 1] * half_dt;
        vel[i * 3 + 2] += acc[i * 3 + 2] * half_dt;
    }
}

extern "C" __global__
void kick_drift_kernel(
    double* __restrict__ pos,
    double* __restrict__ vel,
    const double* __restrict__ acc_c,
    const int* __restrict__ alive,
    double half_dt_c,
    double dt_c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && alive[i] == 1) {
        double vx = vel[i * 3 + 0] + acc_c[i * 3 + 0] * half_dt_c;
        double vy = vel[i * 3 + 1] + acc_c[i * 3 + 1] * half_dt_c;
        double vz = vel[i * 3 + 2] + acc_c[i * 3 + 2] * half_dt_c;
        vel[i * 3 + 0] = vx;
        vel[i * 3 + 1] = vy;
        vel[i * 3 + 2] = vz;
        pos[i * 3 + 0] += vx * dt_c;
        pos[i * 3 + 1] += vy * dt_c;
        pos[i * 3 + 2] += vz * dt_c;
    }
}
"""


class GpuBarnesHutPhysicsEngine:
    """
    100% GPU-Resident Morton Z-Order LBVH Barnes-Hut O(N log N) r-RESPA Engine
    with optional momentum-conserving sink-particle star accretion & 1PN correction.
    """

    def __init__(
        self, pos, vel, masses, sqrt_masses, inv_masses, alive, total_mass, r_planet_est,
        hash_size, damp_prefactor, tang_ratio, eps_sq, use_sink_star, star_r0, inv_c_sq
    ):
        self.n = pos.shape[0]
        self.masses_host = masses
        self.total_mass = float(total_mass)
        self.r_planet_est = float(r_planet_est)
        self.min_dist = float(PARTICLE_RADIUS * 2.0)
        self.inv_cell = 1.0 / self.min_dist
        self.inv_theta_sq = float(1.0 / (BH_THETA * BH_THETA))
        self.eps_sq = float(eps_sq)
        self.inv_c_sq = float(inv_c_sq)
        self.hash_size = int(hash_size)
        self.hash_mask = int(hash_size - 1)
        self.damp_prefactor = float(damp_prefactor)
        self.tang_ratio = float(tang_ratio)
        self.use_sink_star = bool(use_sink_star)
        self.skip_zero = np.int32(1 if self.use_sink_star else 0)
        self.star_m0 = float(masses[0]) if self.use_sink_star else 1.0
        self.star_r0 = float(star_r0) if self.use_sink_star else 0.0

        mod = cp.RawModule(code=CUDA_OCTREE_SOURCE)
        self.k_bbox = mod.get_function("compute_bbox_kernel")
        self.k_morton = mod.get_function("compute_morton_codes_kernel")
        self.k_build_tree = mod.get_function("build_radix_tree_kernel")
        self.k_aggregate = mod.get_function("aggregate_octree_nodes_kernel")
        self.k_bh_gravity = mod.get_function("barnes_hut_gravity_kernel")
        self.k_add_1pn = mod.get_function("add_1pn_star_kernel")
        self.k_sink_accrete = mod.get_function("sink_accrete_kernel")
        self.k_apply_sink = mod.get_function("apply_sink_accretion_kernel")
        self.k_park_dead = mod.get_function("park_dead_particles_kernel")
        self.k_clear_grid = mod.get_function("clear_grid_kernel")
        self.k_build_grid = mod.get_function("build_grid_kernel")
        self.k_contact_kernel = mod.get_function("contact_rayleigh_kernel")
        self.k_half_kick = mod.get_function("half_kick_kernel")
        self.k_kick_drift = mod.get_function("kick_drift_kernel")

        self.tpb = 256
        self.blocks_n = (self.n + self.tpb - 1) // self.tpb
        self.blocks_internal = (max(self.n - 1, 1) + self.tpb - 1) // self.tpb
        self.blocks_hash = (self.hash_size + self.tpb - 1) // self.tpb

        self.stream = cp.cuda.Stream(non_blocking=True)
        num_nodes = 2 * self.n - 1

        with self.stream:
            self.d_pos = cp.asarray(pos, dtype=cp.float64)
            self.d_vel = cp.asarray(vel, dtype=cp.float64)
            self.d_acc_g = cp.zeros((self.n, 3), dtype=cp.float64)
            self.d_acc_c = cp.zeros((self.n, 3), dtype=cp.float64)
            self.d_pot_g = cp.zeros(self.n, dtype=cp.float64)
            self.d_pot_c = cp.zeros(self.n, dtype=cp.float64)
            self.d_masses = cp.asarray(masses, dtype=cp.float64)
            self.d_sqrt_masses = cp.asarray(sqrt_masses, dtype=cp.float64)
            self.d_inv_masses = cp.asarray(inv_masses, dtype=cp.float64)
            self.d_alive = cp.asarray(alive, dtype=cp.int32)
            self.d_star_radius = cp.array([self.star_r0], dtype=cp.float64)
            self.d_sink_accum = cp.zeros(7, dtype=cp.float64)

            # Dynamic-sized spatial hash buffers
            self.d_grid_head = cp.full(self.hash_size, -1, dtype=cp.int32)
            self.d_grid_next = cp.empty(self.n, dtype=cp.int32)

            # Morton Z-Order LBVH buffers (exact 3D AABB + multipole CoM)
            self.d_bbox = cp.empty(6, dtype=cp.float32)
            self.d_bbox_init = cp.array([1e30, 1e30, 1e30, -1e30, -1e30, -1e30], dtype=cp.float32)
            self.d_morton = cp.empty(self.n, dtype=cp.uint64)
            self.d_indices = cp.empty(self.n, dtype=cp.int32)
            self.d_left = cp.empty(max(self.n - 1, 1), dtype=cp.int32)
            self.d_right = cp.empty(max(self.n - 1, 1), dtype=cp.int32)
            self.d_parent = cp.empty(num_nodes, dtype=cp.int32)
            self.d_visits = cp.zeros(max(self.n - 1, 1), dtype=cp.int32)
            self.d_node_cm = cp.empty((num_nodes, 4), dtype=cp.float32)
            self.d_node_min = cp.empty((num_nodes, 4), dtype=cp.float32)
            self.d_node_max = cp.empty((num_nodes, 4), dtype=cp.float32)
            self.d_node_sz = cp.empty(num_nodes, dtype=cp.float32)

        self.h_pos_snap = [alloc_pinned((self.n, 3), np.float64), alloc_pinned((self.n, 3), np.float64)]
        self.h_vel_snap = [alloc_pinned((self.n, 3), np.float64), alloc_pinned((self.n, 3), np.float64)]
        self.h_masses_snap = [alloc_pinned((self.n,), np.float64), alloc_pinned((self.n,), np.float64)]
        self.h_alive_snap = [alloc_pinned((self.n,), np.int32), alloc_pinned((self.n,), np.int32)]

        # Warm up GPU kernels
        self._step_gravity_async()
        self._step_contact_async()
        self.stream.synchronize()

        t0 = time.perf_counter()
        for _ in range(10):
            self._step_gravity_async()
        self.stream.synchronize()
        t_grav_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(10):
            self._step_contact_async()
        self.stream.synchronize()
        t_cont_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

        mode_tag = " + Sink Star" if self.use_sink_star else ""
        if self.inv_c_sq > 0.0:
            mode_tag += " + 1PN"
        self.bench_summary = (
            f"RTX GPU Morton LBVH (theta={BH_THETA}, eps={sqrt(self.eps_sq):.1f}{mode_tag}) + "
            f"{NUM_BAKE_THREADS}-Thread CPU Telemetry | Gravity: {t_grav_ms:.2f}ms | Contact: {t_cont_ms:.2f}ms"
        )

        # Compute initial t = 0 forces and potentials
        self._step_gravity_async()
        self._step_contact_async()
        with self.stream:
            pot_g_gpu = cp.sum(self.d_pot_g)
            pot_c_gpu = cp.sum(self.d_pot_c)
        self.stream.synchronize()
        self.init_pot_g = float(pot_g_gpu.get())
        self.init_pot_c = float(pot_c_gpu.get())

    def describe_split(self):
        return self.bench_summary

    def _step_gravity_async(self):
        with self.stream:
            cp.copyto(self.d_bbox, self.d_bbox_init)
            self.k_bbox((self.blocks_n,), (self.tpb,), (self.d_pos, self.d_bbox, np.int32(self.n)))

            self.k_morton(
                (self.blocks_n,), (self.tpb,),
                (self.d_pos, self.d_bbox, self.d_morton, self.d_indices, np.int32(self.n))
            )
            order = cp.argsort(self.d_morton)
            sorted_codes = self.d_morton[order]
            sorted_indices = self.d_indices[order]

            self.d_visits.fill(0)
            self.k_build_tree(
                (self.blocks_internal,), (self.tpb,),
                (sorted_codes, self.d_left, self.d_right, self.d_parent, np.int32(self.n))
            )
            self.k_aggregate(
                (self.blocks_n,), (self.tpb,),
                (
                    self.d_pos, self.d_masses, sorted_indices,
                    self.d_left, self.d_right, self.d_parent, self.d_visits,
                    self.d_node_cm, self.d_node_min, self.d_node_max, self.d_node_sz,
                    np.int32(self.n)
                )
            )

            self.k_bh_gravity(
                (self.blocks_n,), (self.tpb,),
                (
                    self.d_pos, self.d_masses, self.d_alive, sorted_indices,
                    self.d_left, self.d_right, self.d_node_cm, self.d_node_sz,
                    self.d_acc_g, self.d_pot_g,
                    np.int32(self.n), np.float64(G), np.float32(self.inv_theta_sq),
                    np.float32(self.eps_sq)
                )
            )

            if self.inv_c_sq > 0.0:
                self.k_add_1pn(
                    (self.blocks_n,), (self.tpb,),
                    (
                        self.d_pos, self.d_vel, self.d_masses, self.d_alive,
                        self.d_acc_g, np.int32(self.n), np.float64(G),
                        np.float64(self.inv_c_sq), np.float64(self.eps_sq)
                    )
                )

    def _step_contact_async(self):
        with self.stream:
            self.k_clear_grid(
                (self.blocks_hash,), (self.tpb,),
                (self.d_grid_head, np.int32(self.hash_size))
            )
            self.k_build_grid(
                (self.blocks_n,), (self.tpb,),
                (
                    self.d_pos, self.d_alive, self.d_grid_head, self.d_grid_next,
                    np.int32(self.n), np.float64(self.inv_cell), np.int32(self.hash_mask),
                    self.skip_zero
                )
            )
            self.k_contact_kernel(
                (self.blocks_n,), (self.tpb,),
                (
                    self.d_pos, self.d_vel, self.d_acc_c, self.d_pot_c,
                    self.d_masses, self.d_sqrt_masses, self.d_inv_masses, self.d_alive,
                    self.d_grid_head, self.d_grid_next,
                    np.int32(self.n), np.float64(self.min_dist), np.float64(K_CONTACT),
                    np.float64(self.damp_prefactor), np.float64(self.tang_ratio),
                    np.int32(self.hash_mask), self.skip_zero
                )
            )

    def bake_frames(
        self, recorded_pos, recorded_com, recorded_rpm, recorded_energy,
        recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
        recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed,
        start_frame, num_frames
    ):
        dt_g = dt / GRAVITY_SUBSTEPS
        half_dt_g = 0.5 * dt_g
        dt_c = dt_g / CONTACT_SUBSTEPS
        half_dt_c = 0.5 * dt_c

        prev_futures = [None, None]
        with ThreadPoolExecutor(max_workers=1) as telemetry_pool:
            for f in range(num_frames):
                frame_idx = start_frame + f

                for _ in range(GRAVITY_SUBSTEPS):
                    with self.stream:
                        self.k_half_kick(
                            (self.blocks_n,), (self.tpb,),
                            (self.d_vel, self.d_acc_g, self.d_alive, np.float64(half_dt_g), np.int32(self.n))
                        )

                    for _ in range(CONTACT_SUBSTEPS):
                        with self.stream:
                            self.k_kick_drift(
                                (self.blocks_n,), (self.tpb,),
                                (
                                    self.d_pos, self.d_vel, self.d_acc_c, self.d_alive,
                                    np.float64(half_dt_c), np.float64(dt_c), np.int32(self.n)
                                )
                            )
                            if self.use_sink_star:
                                self.k_sink_accrete(
                                    (self.blocks_n,), (self.tpb,),
                                    (
                                        self.d_pos, self.d_vel, self.d_masses,
                                        self.d_sqrt_masses, self.d_inv_masses, self.d_alive,
                                        self.d_star_radius, self.d_sink_accum,
                                        np.int32(self.n), np.float64(PARTICLE_RADIUS)
                                    )
                                )
                                self.k_apply_sink(
                                    (1,), (1,),
                                    (
                                        self.d_pos, self.d_vel, self.d_masses,
                                        self.d_sqrt_masses, self.d_inv_masses,
                                        self.d_star_radius, self.d_sink_accum,
                                        np.float64(self.star_m0), np.float64(self.star_r0)
                                    )
                                )
                                self.k_park_dead(
                                    (self.blocks_n,), (self.tpb,),
                                    (self.d_pos, self.d_alive, np.int32(self.n))
                                )

                        self._step_contact_async()
                        with self.stream:
                            self.k_half_kick(
                                (self.blocks_n,), (self.tpb,),
                                (self.d_vel, self.d_acc_c, self.d_alive, np.float64(half_dt_c), np.int32(self.n))
                            )

                    self._step_gravity_async()
                    with self.stream:
                        self.k_half_kick(
                            (self.blocks_n,), (self.tpb,),
                            (self.d_vel, self.d_acc_g, self.d_alive, np.float64(half_dt_g), np.int32(self.n))
                        )

                with self.stream:
                    pot_tot_gpu = cp.sum(self.d_pot_g) + cp.sum(self.d_pot_c)

                buf_idx = f & 1
                if prev_futures[buf_idx] is not None:
                    prev_futures[buf_idx].result()

                self.d_pos.get(stream=self.stream, out=self.h_pos_snap[buf_idx])
                self.d_vel.get(stream=self.stream, out=self.h_vel_snap[buf_idx])
                if self.use_sink_star:
                    self.d_masses.get(stream=self.stream, out=self.h_masses_snap[buf_idx])
                    self.d_alive.get(stream=self.stream, out=self.h_alive_snap[buf_idx])
                    star_r_val = float(self.d_star_radius.get()[0])
                else:
                    star_r_val = 0.0
                self.stream.synchronize()

                pot_energy = float(pot_tot_gpu.get())
                masses_buf = self.h_masses_snap[buf_idx] if self.use_sink_star else self.masses_host
                alive_buf = self.h_alive_snap[buf_idx] if self.use_sink_star else np.ones(self.n, dtype=np.int32)

                prev_futures[buf_idx] = telemetry_pool.submit(
                    record_frame_telemetry_numba,
                    self.h_pos_snap[buf_idx], self.h_vel_snap[buf_idx], masses_buf, alive_buf,
                    self.total_mass, pot_energy, self.r_planet_est,
                    star_r_val, self.use_sink_star, frame_idx,
                    recorded_pos, recorded_com, recorded_rpm, recorded_energy,
                    recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
                    recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed
                )

            for fut in prev_futures:
                if fut is not None:
                    fut.result()

    def release(self):
        """Frees all CUDA VRAM buffers so Phase 2 OpenGL gets full GPU memory."""
        del (
            self.d_pos, self.d_vel, self.d_acc_g, self.d_acc_c,
            self.d_pot_g, self.d_pot_c, self.d_masses, self.d_sqrt_masses, self.d_inv_masses,
            self.d_alive, self.d_star_radius, self.d_sink_accum,
            self.d_grid_head, self.d_grid_next, self.d_bbox, self.d_bbox_init,
            self.d_morton, self.d_indices, self.d_left, self.d_right,
            self.d_parent, self.d_visits, self.d_node_cm, self.d_node_min,
            self.d_node_max, self.d_node_sz
        )
        cp.get_default_memory_pool().free_all_blocks()


# ==============================================================================
# PHASE 1C: PURE CPU FALLBACK BAKER (Used only if CuPy is not installed)
# ==============================================================================

@njit(fastmath=True)
def bake_chunk_single(
    pos, vel, acc_g, acc_c, pot_arr, masses, sqrt_masses, inv_masses, alive,
    total_mass, grid_head, grid_next,
    recorded_pos, recorded_com, recorded_rpm, recorded_energy, recorded_ke, recorded_pe,
    recorded_ang_mom, recorded_lin_mom, recorded_star_pos, recorded_star_radius,
    recorded_star_mass_pct, recorded_absorbed, start_frame, num_frames,
    G_const, eps_sq, inv_c_sq, dt_frame, grav_substeps, contact_substeps, min_dist, k_contact,
    damp_prefactor, tang_ratio, r_planet_est, hash_size, hash_mask,
    use_sink_star, star_radius_arr, star_m0, star_r0, part_radius
):
    n = pos.shape[0]
    dt_g = dt_frame / grav_substeps
    half_dt_g = 0.5 * dt_g
    dt_c = dt_g / contact_substeps
    half_dt_c = 0.5 * dt_c

    for f in range(num_frames):
        frame_idx = start_frame + f
        pot_grav = 0.0
        pot_contact = 0.0

        for _ in range(grav_substeps):
            for i in range(n):
                if alive[i] == 1:
                    vel[i, 0] += acc_g[i, 0] * half_dt_g
                    vel[i, 1] += acc_g[i, 1] * half_dt_g
                    vel[i, 2] += acc_g[i, 2] * half_dt_g

            for _ in range(contact_substeps):
                for i in range(n):
                    if alive[i] == 1:
                        vx = vel[i, 0] + acc_c[i, 0] * half_dt_c
                        vy = vel[i, 1] + acc_c[i, 1] * half_dt_c
                        vz = vel[i, 2] + acc_c[i, 2] * half_dt_c

                        vel[i, 0] = vx
                        vel[i, 1] = vy
                        vel[i, 2] = vz

                        pos[i, 0] += vx * dt_c
                        pos[i, 1] += vy * dt_c
                        pos[i, 2] += vz * dt_c

                if use_sink_star:
                    apply_sink_accretion_cpu(
                        pos, vel, masses, sqrt_masses, inv_masses, alive,
                        star_radius_arr, star_m0, star_r0, part_radius
                    )

                pot_contact = compute_contact_rayleigh_single(
                    pos, vel, acc_c, masses, sqrt_masses, inv_masses, alive, grid_head, grid_next,
                    min_dist, k_contact, damp_prefactor, tang_ratio, hash_size, hash_mask, use_sink_star
                )

                for i in range(n):
                    if alive[i] == 1:
                        vel[i, 0] += acc_c[i, 0] * half_dt_c
                        vel[i, 1] += acc_c[i, 1] * half_dt_c
                        vel[i, 2] += acc_c[i, 2] * half_dt_c

            pot_grav = compute_gravity_single(pos, acc_g, masses, alive, G_const, eps_sq)
            if inv_c_sq > 0.0:
                add_1pn_star_cpu(pos, vel, acc_g, masses, alive, G_const, inv_c_sq, eps_sq)
            for i in range(n):
                if alive[i] == 1:
                    vel[i, 0] += acc_g[i, 0] * half_dt_g
                    vel[i, 1] += acc_g[i, 1] * half_dt_g
                    vel[i, 2] += acc_g[i, 2] * half_dt_g

        record_frame_telemetry_numba(
            pos, vel, masses, alive, total_mass, pot_grav + pot_contact, r_planet_est,
            star_radius_arr[0], use_sink_star, frame_idx,
            recorded_pos, recorded_com, recorded_rpm, recorded_energy,
            recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
            recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed
        )


@njit(parallel=True, fastmath=True)
def bake_chunk_parallel(
    pos, vel, acc_g, acc_c, pot_arr, px_arr, py_arr, pz_arr,
    masses, sqrt_masses, inv_masses, alive, total_mass, grid_head, grid_next,
    recorded_pos, recorded_com, recorded_rpm, recorded_energy, recorded_ke, recorded_pe,
    recorded_ang_mom, recorded_lin_mom, recorded_star_pos, recorded_star_radius,
    recorded_star_mass_pct, recorded_absorbed, start_frame, num_frames,
    G_const, eps_sq, inv_c_sq, dt_frame, grav_substeps, contact_substeps, min_dist, k_contact,
    damp_prefactor, tang_ratio, r_planet_est, hash_size, hash_mask,
    use_sink_star, star_radius_arr, star_m0, star_r0, part_radius
):
    n = pos.shape[0]
    dt_g = dt_frame / grav_substeps
    half_dt_g = 0.5 * dt_g
    dt_c = dt_g / contact_substeps
    half_dt_c = 0.5 * dt_c

    for f in range(num_frames):
        frame_idx = start_frame + f
        pot_grav = 0.0
        pot_contact = 0.0

        for _ in range(grav_substeps):
            for i in prange(n):
                if alive[i] == 1:
                    vel[i, 0] += acc_g[i, 0] * half_dt_g
                    vel[i, 1] += acc_g[i, 1] * half_dt_g
                    vel[i, 2] += acc_g[i, 2] * half_dt_g

            for _ in range(contact_substeps):
                for i in prange(n):
                    if alive[i] == 1:
                        vx = vel[i, 0] + acc_c[i, 0] * half_dt_c
                        vy = vel[i, 1] + acc_c[i, 1] * half_dt_c
                        vz = vel[i, 2] + acc_c[i, 2] * half_dt_c

                        vel[i, 0] = vx
                        vel[i, 1] = vy
                        vel[i, 2] = vz

                        pos[i, 0] += vx * dt_c
                        pos[i, 1] += vy * dt_c
                        pos[i, 2] += vz * dt_c

                if use_sink_star:
                    apply_sink_accretion_cpu(
                        pos, vel, masses, sqrt_masses, inv_masses, alive,
                        star_radius_arr, star_m0, star_r0, part_radius
                    )

                pot_contact = compute_contact_rayleigh_parallel(
                    pos, vel, acc_c, pot_arr, masses, sqrt_masses, inv_masses, alive,
                    grid_head, grid_next, min_dist, k_contact, damp_prefactor, tang_ratio,
                    hash_size, hash_mask, use_sink_star
                )

                for i in prange(n):
                    if alive[i] == 1:
                        vel[i, 0] += acc_c[i, 0] * half_dt_c
                        vel[i, 1] += acc_c[i, 1] * half_dt_c
                        vel[i, 2] += acc_c[i, 2] * half_dt_c

            pot_grav = compute_gravity_soa_parallel(
                pos, px_arr, py_arr, pz_arr, acc_g, pot_arr, masses, alive, G_const, eps_sq, 0, n
            )
            if inv_c_sq > 0.0:
                add_1pn_star_cpu(pos, vel, acc_g, masses, alive, G_const, inv_c_sq, eps_sq)
            for i in prange(n):
                if alive[i] == 1:
                    vel[i, 0] += acc_g[i, 0] * half_dt_g
                    vel[i, 1] += acc_g[i, 1] * half_dt_g
                    vel[i, 2] += acc_g[i, 2] * half_dt_g

        record_frame_telemetry_numba(
            pos, vel, masses, alive, total_mass, pot_grav + pot_contact, r_planet_est,
            star_radius_arr[0], use_sink_star, frame_idx,
            recorded_pos, recorded_com, recorded_rpm, recorded_energy,
            recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
            recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed
        )


def detect_active_gpu(plotter):
    """Reads the active OpenGL hardware renderer string after the context is initialized."""
    try:
        caps = plotter.ren_win.ReportCapabilities()
        for line in caps.splitlines():
            if "OpenGL renderer string:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "OpenGL Hardware Renderer"


# ==============================================================================
# SYNCHRONIZED REAL-TIME TELEMETRY GRAPH WIDGET (Cached QPixmap for 30+ FPS)
# ==============================================================================

def _compute_axis_bounds(arr, pad_frac=0.12, min_rel_span=1e-4):
    ymin = float(np.min(arr))
    ymax = float(np.max(arr))
    span = ymax - ymin
    mid = 0.5 * (ymax + ymin)
    scale = max(abs(mid), 1e-12)
    if span < min_rel_span * scale:
        half = 0.5 * max(min_rel_span * scale, 1e-9)
        return mid - half, mid + half
    pad = pad_frac * span
    return ymin - pad, ymax + pad


class PhysicsTelemetryWidget(QtWidgets.QWidget):
    """Hardware-composited Qt widget displaying time-synced E, KE, PE, |L|, and |P| curves."""

    def __init__(self, total_e, ke, pe, ang_mom, lin_mom, fps, on_scrub_callback, parent=None):
        super().__init__(parent)
        self.total_e = total_e
        self.ke = ke
        self.pe = pe
        self.ang_mom = ang_mom
        self.lin_mom = lin_mom
        self.fps = float(fps)
        self.on_scrub = on_scrub_callback
        self.total_frames = len(total_e)
        self.duration_sec = max((self.total_frames - 1) / self.fps, 1e-6)
        self.current_idx = 0
        self._last_plot_rect = QtCore.QRectF()
        self._bg_cache = None
        self._panel_rects = []

        self.setMinimumWidth(390)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

        max_pts = 1000
        if self.total_frames <= max_pts:
            self.plot_indices = np.arange(self.total_frames, dtype=np.int32)
        else:
            idx = np.linspace(0, self.total_frames - 1, max_pts, dtype=np.int32)
            idx[0] = 0
            idx[-1] = self.total_frames - 1
            self.plot_indices = np.unique(idx)

        self.x_norm_full = self.plot_indices.astype(np.float64) / max(self.total_frames - 1, 1)

        self.e_min, self.e_max = _compute_axis_bounds(self.total_e)
        self.e_norm = (self.total_e[self.plot_indices] - self.e_min) / (self.e_max - self.e_min)

        ke_pe_min = min(float(np.min(self.ke)), float(np.min(self.pe)))
        ke_pe_max = max(float(np.max(self.ke)), float(np.max(self.pe)))
        self.kepe_min, self.kepe_max = _compute_axis_bounds(np.array([ke_pe_min, ke_pe_max]))
        self.ke_norm = (self.ke[self.plot_indices] - self.kepe_min) / (self.kepe_max - self.kepe_min)
        self.pe_norm = (self.pe[self.plot_indices] - self.kepe_min) / (self.kepe_max - self.kepe_min)
        self.zero_kepe_norm = (0.0 - self.kepe_min) / (self.kepe_max - self.kepe_min)

        self.l_min, self.l_max = _compute_axis_bounds(self.ang_mom)
        self.l_norm = (self.ang_mom[self.plot_indices] - self.l_min) / (self.l_max - self.l_min)

        self.p_min, self.p_max = _compute_axis_bounds(self.lin_mom)
        self.p_norm = (self.lin_mom[self.plot_indices] - self.p_min) / (self.p_max - self.p_min)

        self.font_title = QtGui.QFont("Consolas", 9, QtGui.QFont.Weight.Bold)
        self.font_mono = QtGui.QFont("Consolas", 8)

        self.bg_color = QtGui.QColor(12, 14, 18)
        self.panel_bg = QtGui.QColor(20, 23, 30)
        self.border_pen = QtGui.QPen(QtGui.QColor(52, 58, 72), 1.0)
        self.grid_pen = QtGui.QPen(QtGui.QColor(38, 43, 54), 1.0, QtCore.Qt.PenStyle.DashLine)
        self.playhead_pen = QtGui.QPen(QtGui.QColor(240, 248, 255, 210), 1.4)

        self.c_total_e = QtGui.QColor(56, 189, 248)
        self.c_ke = QtGui.QColor(248, 113, 113)
        self.c_pe = QtGui.QColor(52, 211, 153)
        self.c_ang = QtGui.QColor(251, 191, 36)
        self.c_lin = QtGui.QColor(192, 132, 252)

    def set_frame(self, idx):
        if idx != self.current_idx:
            self.current_idx = idx
            self.update()

    def _scrub_from_mouse_x(self, x_pos):
        if self._last_plot_rect.width() <= 1.0:
            return
        frac = (x_pos - self._last_plot_rect.left()) / self._last_plot_rect.width()
        frac = min(max(frac, 0.0), 1.0)
        target_idx = int(round(frac * (self.total_frames - 1)))
        self.on_scrub(target_idx)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = event.position() if hasattr(event, "position") else event.localPos()
            self._scrub_from_mouse_x(pos.x())

    def mouseMoveEvent(self, event):
        if event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            pos = event.position() if hasattr(event, "position") else event.localPos()
            self._scrub_from_mouse_x(pos.x())

    def _ensure_bg_cache(self):
        sz = self.size()
        if self._bg_cache is not None and self._bg_cache.size() == sz:
            return
        self._bg_cache = QtGui.QPixmap(sz)
        painter = QtGui.QPainter(self._bg_cache)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), self.bg_color)

        W, H = float(self.width()), float(self.height())
        outer_margin, gap = 10.0, 10.0
        panel_h = max((H - 2.0 * outer_margin - 2.0 * gap) / 3.0, 90.0)
        self._panel_rects = []

        titles = [
            "TOTAL ENERGY (E = KE + PE)",
            "KINETIC (KE) & POTENTIAL (PE)",
            "MOMENTUM: ANGULAR |L| & LINEAR |P|",
        ]

        for p_idx, title in enumerate(titles):
            top = outer_margin + p_idx * (panel_h + gap)
            card = QtCore.QRectF(outer_margin, top, W - 2.0 * outer_margin, panel_h)
            painter.setBrush(self.panel_bg)
            painter.setPen(self.border_pen)
            painter.drawRoundedRect(card, 6.0, 6.0)

            header_rect = QtCore.QRectF(card.left() + 10.0, card.top() + 5.0, card.width() - 20.0, 18.0)
            painter.setFont(self.font_title)
            painter.setPen(QtGui.QColor(220, 226, 238))
            painter.drawText(header_rect, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, title)

            top_offset = 26.0 if p_idx == 0 else 39.0
            plot_rect = QtCore.QRectF(
                card.left() + 56.0, card.top() + top_offset,
                max(card.width() - 68.0, 40.0),
                max(card.height() - top_offset - 20.0, 30.0),
            )
            self._panel_rects.append((card, header_rect, plot_rect))
            self._last_plot_rect = plot_rect

            painter.setPen(self.grid_pen)
            for g_step in (0.0, 0.5, 1.0):
                gy = plot_rect.bottom() - g_step * plot_rect.height()
                painter.drawLine(QtCore.QPointF(plot_rect.left(), gy), QtCore.QPointF(plot_rect.right(), gy))

            if p_idx == 1 and 0.0 < self.zero_kepe_norm < 1.0:
                zy = plot_rect.bottom() - self.zero_kepe_norm * plot_rect.height()
                painter.setPen(QtGui.QPen(QtGui.QColor(95, 105, 125, 140), 1.0, QtCore.Qt.PenStyle.DotLine))
                painter.drawLine(QtCore.QPointF(plot_rect.left(), zy), QtCore.QPointF(plot_rect.right(), zy))

            painter.setFont(self.font_mono)
            painter.setPen(QtGui.QColor(145, 154, 172))
            if p_idx == 0:
                y_top_lbl, y_bot_lbl = f"{self.e_max:.1e}", f"{self.e_min:.1e}"
            elif p_idx == 1:
                y_top_lbl, y_bot_lbl = f"{self.kepe_max:.1e}", f"{self.kepe_min:.1e}"
            else:
                y_top_lbl, y_bot_lbl = f"{self.l_max:.2e}", f"{self.l_min:.2e}"
            painter.drawText(
                QtCore.QRectF(card.left() + 4.0, plot_rect.top() - 7.0, 48.0, 14.0),
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                y_top_lbl,
            )
            painter.drawText(
                QtCore.QRectF(card.left() + 4.0, plot_rect.bottom() - 7.0, 48.0, 14.0),
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                y_bot_lbl,
            )
            painter.drawText(
                QtCore.QRectF(plot_rect.left(), plot_rect.bottom() + 2.0, 50.0, 14.0),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                "0.0s",
            )
            painter.drawText(
                QtCore.QRectF(plot_rect.right() - 60.0, plot_rect.bottom() + 2.0, 60.0, 14.0),
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                f"{self.duration_sec:.1f}s",
            )

            w, h, x0, y_bot = plot_rect.width(), plot_rect.height(), plot_rect.left(), plot_rect.bottom()
            xs = x0 + self.x_norm_full * w

            def _stroke(y_norm, col):
                painter.setPen(QtGui.QPen(col, 1.6))
                poly = QtGui.QPolygonF(
                    [QtCore.QPointF(float(xs[k]), float(y_bot - y_norm[k] * h)) for k in range(len(xs))]
                )
                painter.drawPolyline(poly)

            if p_idx == 0:
                _stroke(self.e_norm, self.c_total_e)
            elif p_idx == 1:
                _stroke(self.ke_norm, self.c_ke)
                _stroke(self.pe_norm, self.c_pe)
            else:
                _stroke(self.l_norm, self.c_ang)
                _stroke(self.p_norm, self.c_lin)

        painter.end()

    def paintEvent(self, event):
        self._ensure_bg_cache()
        painter = QtGui.QPainter(self)
        painter.drawPixmap(0, 0, self._bg_cache)

        idx = self.current_idx
        t_now = idx / self.fps
        x_frac = idx / max(self.total_frames - 1, 1)

        painter.setFont(self.font_mono)
        for p_idx, (card, header_rect, plot_rect) in enumerate(self._panel_rects):
            x_play = float(plot_rect.left() + x_frac * plot_rect.width())
            painter.setPen(self.playhead_pen)
            painter.drawLine(QtCore.QPointF(x_play, plot_rect.top()), QtCore.QPointF(x_play, plot_rect.bottom()))

            if p_idx == 0:
                painter.setPen(self.c_total_e)
                painter.drawText(
                    header_rect,
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    f"E = {self.total_e[idx]:.3e}",
                )
                painter.setPen(QtGui.QColor(235, 242, 255))
                lbl_x = min(max(x_play - 22.0, plot_rect.left()), plot_rect.right() - 44.0)
                painter.drawText(
                    QtCore.QRectF(lbl_x, plot_rect.bottom() + 2.0, 46.0, 14.0),
                    QtCore.Qt.AlignmentFlag.AlignCenter,
                    f"{t_now:.1f}s",
                )
            elif p_idx == 1:
                sub_rect = QtCore.QRectF(card.left() + 10.0, card.top() + 21.0, card.width() - 20.0, 15.0)
                painter.setPen(self.c_ke)
                painter.drawText(
                    sub_rect,
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    f"KE = {self.ke[idx]:.2e}",
                )
                painter.setPen(self.c_pe)
                painter.drawText(
                    sub_rect,
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    f"PE = {self.pe[idx]:.2e}",
                )
            else:
                sub_rect = QtCore.QRectF(card.left() + 10.0, card.top() + 21.0, card.width() - 20.0, 15.0)
                painter.setPen(self.c_ang)
                painter.drawText(
                    sub_rect,
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    f"|L| = {self.ang_mom[idx]:.3e}",
                )
                painter.setPen(self.c_lin)
                painter.drawText(
                    sub_rect,
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    f"|P| = {self.lin_mom[idx]:.2e}",
                )

        painter.end()


# ==============================================================================
# INTERACTIVE SETUP & PHASE 1: PRE-COMPUTE ALL PHYSICS
# ==============================================================================

print("Select Formation Scenario (v14):")
print("  [1] 2-Planet Binary Formation (original bar-fission split)")
print("  [2] Planet with Moons / Ring (smooth central sphere + orbiting moons)")
print("  [3] Solar System-Like (massive sink star + 1PN relativity + Keplerian disk)")
print("  [4] Oblique Planetary Collision (2 bodies, mass ratio 30/70 to 70/30)")
scenario_raw = input("Enter scenario choice (1, 2, 3, or 4) [Press Enter for 3]: ").strip()
if scenario_raw not in SCENARIO_PRESETS:
    scenario_raw = "3"

preset = SCENARIO_PRESETS[scenario_raw]
scenario_name = preset["name"]
INNER_ORBIT_FRAC = preset["inner_orbit_frac"]
OUTER_ORBIT_BOOST = preset["outer_orbit_boost"]
ORBIT_PROFILE_EXP = preset["orbit_profile_exp"]
POLAR_FLATTEN = preset["polar_flatten"]
RADIAL_EXP = preset["radial_exp"]
INNER_RADIUS = preset["inner_radius"]
TANGENTIAL_DISP = preset["tangential_disp"]
TANGENTIAL_FRIC_RATIO = preset["tangential_fric_ratio"]
RAYLEIGH_ZETA = preset["rayleigh_zeta"]
USE_SINK_STAR = preset["use_sink_star"]
USE_COLLISION_BODIES = preset["use_collision_bodies"]
USE_RELATIVITY_1PN = preset.get("use_relativity_1pn", False)
REL_C_MULT = preset.get("rel_c_mult", 0.0)
STAR_MASS_RATIO = preset["star_mass_ratio"]
STAR_INIT_RADIUS = preset["star_init_radius"]

DAMP_PREFACTOR = 2.0 * RAYLEIGH_ZETA * sqrt(K_CONTACT)
min_dist = PARTICLE_RADIUS * 2.0

k_raw = input("Enter number of particles in thousands (e.g., 50 for 50,000) [Press Enter for 50]: ").strip()
n_thousands = max(0.01, float(k_raw)) if k_raw else 50.0
n_particles = max(20, int(round(n_thousands * 1000.0)))

seconds_raw = input("Enter simulation duration in seconds [Press Enter for 30s]: ").strip()
duration_sec = max(0.5, float(seconds_raw)) if seconds_raw else 30.0
total_frames = max(10, int(round(duration_sec * PLAYBACK_FPS)))

hash_size = compute_dynamic_hash_size(n_particles)
hash_mask = hash_size - 1

rng = np.random.default_rng()

# Allocate particle arrays
pos = np.empty((n_particles, 3), dtype=np.float64)
vel = np.zeros((n_particles, 3), dtype=np.float64)
masses = rng.uniform(MIN_MASS, MAX_MASS, size=n_particles).astype(np.float64)
alive = np.ones(n_particles, dtype=np.int32)

mass_span = max(MAX_MASS - MIN_MASS, 1e-6)
t = (masses - MIN_MASS) / mass_span
colors_u8 = np.clip(
    np.column_stack((t, 0.2 * (1.0 - t), 1.0 - t)) * 255.0, 0, 255
).astype(np.uint8)

r_max = 18.0 * sqrt(n_particles)
r_disk_max = r_max

if USE_COLLISION_BODIES:
    star_m0 = 0.0
    ratio_raw = input("Enter Body 1 mass share % (30 to 70) [Press Enter for random]: ").strip()
    if ratio_raw:
        frac_1 = min(0.70, max(0.30, float(ratio_raw) / 100.0))
    else:
        frac_1 = float(rng.uniform(0.30, 0.70))

    n1 = max(10, min(n_particles - 10, int(round(n_particles * frac_1))))
    n2 = n_particles - n1

    pos1, r1 = build_packed_sphere_positions(n1, PARTICLE_RADIUS, rng)
    pos2, r2 = build_packed_sphere_positions(n2, PARTICLE_RADIUS, rng)

    m1 = float(np.sum(masses[:n1]))
    m2 = float(np.sum(masses[n1:]))
    m_tot_pair = m1 + m2
    actual_pct1 = 100.0 * m1 / m_tot_pair
    actual_pct2 = 100.0 * m2 / m_tot_pair

    # Distinct warm-orange vs cool-cyan palettes so mixing/stripping is obvious
    colors_u8[:n1] = np.clip(
        np.column_stack((0.95 - 0.15 * t[:n1], 0.45 + 0.30 * t[:n1], 0.15 + 0.10 * t[:n1])) * 255.0, 0, 255
    ).astype(np.uint8)
    colors_u8[n1:] = np.clip(
        np.column_stack((0.15 + 0.15 * t[n1:], 0.55 + 0.30 * t[n1:], 0.95 - 0.10 * t[n1:])) * 255.0, 0, 255
    ).astype(np.uint8)

    r_sum = r1 + r2
    d0 = 8.8 * r_sum
    impact_b = preset["impact_param_frac"] * r_sum

    # Place bodies in the CoM frame along X with oblique offset along Y
    c1 = np.array([-d0 * (m2 / m_tot_pair), -impact_b * (m2 / m_tot_pair), 0.0], dtype=np.float64)
    c2 = np.array([+d0 * (m1 / m_tot_pair), +impact_b * (m1 / m_tot_pair), 0.0], dtype=np.float64)
    pos[:n1] = pos1 + c1
    pos[n1:] = pos2 + c2

    # Approach speed computed from energy conservation to hit at impact_vel_esc_mult * v_esc
    v_esc = sqrt(2.0 * G * m_tot_pair / r_sum)
    v_imp = preset["impact_vel_esc_mult"] * v_esc
    v0_sq = max(v_imp * v_imp - 2.0 * G * m_tot_pair * (1.0 / r_sum - 1.0 / d0), 0.0)
    v0 = sqrt(v0_sq)

    vel[:n1, 0] = +v0 * (m2 / m_tot_pair)
    vel[n1:, 0] = -v0 * (m1 / m_tot_pair)

    print(
        f"Oblique Collision: Body1={actual_pct1:.1f}% (n={n1:,}, R={r1:.1f}) vs "
        f"Body2={actual_pct2:.1f}% (n={n2:,}, R={r2:.1f}) | "
        f"sep={d0:.1f}, b={impact_b:.1f}, v0={v0:.2f} (v_imp={v_imp:.2f}, v_esc={v_esc:.2f})"
    )

elif USE_SINK_STAR:
    # Case 3: Particle 0 is the massive sink-particle star at the origin
    disk_mass_est = float(np.sum(masses[1:]))
    star_m0 = STAR_MASS_RATIO * disk_mass_est
    masses[0] = star_m0
    pos[0, :] = 0.0

    # Color index 0 warm gold (hidden inside the larger pv.Sphere star actor)
    colors_u8[0] = np.array([255, 200, 60], dtype=np.uint8)

    # Protoplanetary disk spawned cleanly outside the fluid Roche limit
    mean_disk_mass = disk_mass_est / max(n_particles - 1, 1)
    r_roche_fluid = 2.44 * PARTICLE_RADIUS * ((star_m0 / mean_disk_mass) ** (1.0 / 3.0))
    r_roche_rigid = 1.26 * PARTICLE_RADIUS * ((star_m0 / mean_disk_mass) ** (1.0 / 3.0))

    r_gap = max(r_roche_fluid, STAR_INIT_RADIUS * 1.5, INNER_RADIUS)
    r_disk_max = max(r_max, r_gap * 3.5)
    print(f"Roche limit: rigid={r_roche_rigid:.1f}, fluid={r_roche_fluid:.1f} -> spawning disk at r_gap={r_gap:.1f}..{r_disk_max:.1f}")

    n_disk = n_particles - 1
    th_d = rng.uniform(0.0, 2.0 * pi, size=n_disk)
    rad_d = r_gap + (r_disk_max - r_gap) * (rng.random(n_disk) ** RADIAL_EXP)
    z_thick = rng.standard_normal(n_disk) * (r_disk_max * POLAR_FLATTEN * 0.35)

    pos[1:, 0] = rad_d * np.cos(th_d)
    pos[1:, 1] = z_thick
    pos[1:, 2] = rad_d * np.sin(th_d)
else:
    star_m0 = 0.0
    # Cases 1 & 2: Single proto-planetary cloud (flattened along spin axis Y by POLAR_FLATTEN)
    theta = rng.uniform(0.0, 2.0 * pi, size=n_particles)
    cos_phi = rng.uniform(-1.0, 1.0, size=n_particles)
    sin_phi = np.sqrt(1.0 - cos_phi * cos_phi)
    radius = INNER_RADIUS + (r_max - INNER_RADIUS) * (rng.random(n_particles) ** RADIAL_EXP)

    pos[:, 0] = radius * sin_phi * np.cos(theta)
    pos[:, 1] = radius * sin_phi * np.sin(theta) * POLAR_FLATTEN
    pos[:, 2] = radius * cos_phi

sqrt_masses = np.sqrt(masses)
inv_masses = 1.0 / masses

# 2. Find initial mass-weighted Center of Mass (CoM)
total_mass = float(np.sum(masses))
com = np.sum(pos * masses[:, None], axis=0) / total_mass

rel_to_com = pos - com
dists_from_com = np.linalg.norm(rel_to_com, axis=1)
max_r_from_com = max(float(np.max(dists_from_com)), 1.0)
r_hat = rel_to_com / np.maximum(dists_from_com[:, None], 1e-9)

tilt_rad = radians(AXIAL_TILT_DEG)
spin_axis = np.array([sin(tilt_rad), cos(tilt_rad), 0.0], dtype=np.float64)

inv_c_sq = 0.0
if not USE_COLLISION_BODIES:
    # 3. Compute local circular orbital speed v_circ(r) from enclosed mass M(<r)
    order = np.argsort(dists_from_com)
    m_enclosed = np.empty(n_particles, dtype=np.float64)
    m_enclosed[order] = np.cumsum(masses[order])
    v_circ = np.sqrt(G * m_enclosed / np.maximum(dists_from_com, 25.0))

    if USE_SINK_STAR and USE_RELATIVITY_1PN and REL_C_MULT > 0.0:
        v_inner_ref = float(np.max(v_circ[1:]))
        c_sim = REL_C_MULT * v_inner_ref
        inv_c_sq = 1.0 / (c_sim * c_sim)
        print(f"1PN Relativity enabled: v_inner={v_inner_ref:.2f}, c_sim={c_sim:.2f} ({REL_C_MULT:.1f}x inner orbital speed)")

    # 4. Coherent sub-Keplerian / Keplerian tangential velocity around tilted spin axis
    tang_vec = np.cross(spin_axis, rel_to_com)
    tang_norm = np.linalg.norm(tang_vec, axis=1, keepdims=True)
    tang_hat = tang_vec / np.maximum(tang_norm, 1e-9)

    radial_frac = dists_from_com / max_r_from_com
    orbital_frac = INNER_ORBIT_FRAC + OUTER_ORBIT_BOOST * (radial_frac ** ORBIT_PROFILE_EXP)
    if USE_SINK_STAR:
        orbital_frac[0] = 0.0

    v_orbit = orbital_frac[:, None] * v_circ[:, None] * tang_hat

    # 5. Add 3D isotropic tangential orbital dispersion (perpendicular to r_hat, zero net L or P)
    raw_rand = rng.standard_normal((n_particles, 3))
    v_disp = raw_rand - np.sum(raw_rand * r_hat, axis=1)[:, None] * r_hat
    v_disp_norm = np.linalg.norm(v_disp, axis=1, keepdims=True)
    disp_scale = np.full(n_particles, TANGENTIAL_DISP, dtype=np.float64)
    if USE_SINK_STAR:
        disp_scale[0] = 0.0
    v_disp = (v_disp / np.maximum(v_disp_norm, 1e-9)) * (disp_scale[:, None] * v_circ[:, None])

    v_disp -= np.sum(v_disp * masses[:, None], axis=0) / total_mass
    l_disp = np.sum(masses[:, None] * np.cross(rel_to_com, v_disp), axis=0)
    r_sq_sum = float(np.sum(masses * np.sum(rel_to_com * rel_to_com, axis=1)))
    inertia_tensor = r_sq_sum * np.eye(3) - (rel_to_com.T * masses) @ rel_to_com
    if np.linalg.cond(inertia_tensor) < 1e10:
        omega_corr = np.linalg.solve(inertia_tensor, l_disp)
        v_disp -= np.cross(omega_corr, rel_to_com)

    vel = v_orbit + v_disp
    if USE_SINK_STAR:
        vel[0, :] = 0.0

# Subtract net CoM velocity so the forming system stays anchored in space
v_com = np.sum(vel * masses[:, None], axis=0) / total_mass
vel -= v_com

# Estimate collapsed planet radius for core RPM telemetry & physical time scaling
r_planet_est = PARTICLE_RADIUS * (0.82 * n_particles / 0.58) ** (1.0 / 3.0)
real_sec_per_sim, scale_label = compute_real_time_scale(
    scenario_raw, total_mass, masses[0] if USE_SINK_STAR else 0.0,
    r_planet_est, r_disk_max if USE_SINK_STAR else r_max
)
total_real_sec = total_frames * dt * real_sec_per_sim
total_real_str = format_phys_time(total_real_sec)
print(
    f"Physical Scale ({scale_label}): 1 sim-unit = {format_phys_time(real_sec_per_sim)} | "
    f"Total run = {total_real_str}"
)

rel_dot_axis = rel_to_com @ spin_axis
r_perp_sq = np.maximum(np.sum(rel_to_com ** 2, axis=1) - rel_dot_axis ** 2, 0.0)
i_cloud_total = max(float(np.sum(masses * r_perp_sq)), 1.0)
l_init_vec = np.sum(masses[:, None] * np.cross(rel_to_com, vel), axis=0)
l_init_axis = float(np.dot(l_init_vec, spin_axis))
init_omega = l_init_axis / i_cloud_total

# Pre-allocate RAM trajectory & physics telemetry buffers
recorded_pos = np.empty((total_frames, n_particles, 3), dtype=np.float32)
recorded_com = np.empty((total_frames, 3), dtype=np.float32)
recorded_rpm = np.zeros(total_frames, dtype=np.float32)
recorded_energy = np.zeros(total_frames, dtype=np.float64)
recorded_ke = np.zeros(total_frames, dtype=np.float64)
recorded_pe = np.zeros(total_frames, dtype=np.float64)
recorded_ang_mom = np.zeros(total_frames, dtype=np.float64)
recorded_lin_mom = np.zeros(total_frames, dtype=np.float64)
recorded_star_pos = np.zeros((total_frames, 3), dtype=np.float32)
recorded_star_radius = np.zeros(total_frames, dtype=np.float32)
recorded_star_mass_pct = np.zeros(total_frames, dtype=np.float32)
recorded_absorbed = np.zeros(total_frames, dtype=np.int32)

star_radius_arr = np.array([STAR_INIT_RADIUS], dtype=np.float64)

# Initialize GPU Morton LBVH Barnes-Hut engine (or fallback cleanly to multi-core CPU)
bh_engine = None
if HAS_CUPY and n_particles >= 256:
    try:
        dev_props = cp.cuda.runtime.getDeviceProperties(0)
        gpu_dev_name = dev_props["name"].decode("utf-8", errors="ignore")
        print(f"\nInitializing {gpu_dev_name} Morton LBVH O(N log N) + {NUM_BAKE_THREADS}-Thread CPU engine (v14)...")
        bh_engine = GpuBarnesHutPhysicsEngine(
            pos, vel, masses, sqrt_masses, inv_masses, alive, total_mass, r_planet_est,
            hash_size, DAMP_PREFACTOR, TANGENTIAL_FRIC_RATIO, GRAVITY_EPS_SQ,
            USE_SINK_STAR, STAR_INIT_RADIUS, inv_c_sq
        )
        init_pot_g = bh_engine.init_pot_g
        init_pot_c = bh_engine.init_pot_c
    except Exception as exc:
        print(f"[Notice] GPU Barnes-Hut initialization skipped ({exc}). Using CPU engine.")
        bh_engine = None

if bh_engine is None:
    active_threads = get_num_threads()
    acc_g = np.zeros((n_particles, 3), dtype=np.float64)
    acc_c = np.zeros((n_particles, 3), dtype=np.float64)
    pot_arr = np.zeros(n_particles, dtype=np.float64)
    px_arr = np.empty(n_particles, dtype=np.float64)
    py_arr = np.empty(n_particles, dtype=np.float64)
    pz_arr = np.empty(n_particles, dtype=np.float64)
    grid_head = np.full(hash_size, -1, dtype=np.int32)
    grid_next = np.empty(n_particles, dtype=np.int32)

    print(f"\nCompiling CPU Lagrangian + Rayleigh r-RESPA engine ({active_threads} threads)...")
    if n_particles >= PARALLEL_THRESHOLD:
        init_pot_g = compute_gravity_soa_parallel(
            pos, px_arr, py_arr, pz_arr, acc_g, pot_arr, masses, alive, G, GRAVITY_EPS_SQ, 0, n_particles
        )
        if inv_c_sq > 0.0:
            add_1pn_star_cpu(pos, vel, acc_g, masses, alive, G, inv_c_sq, GRAVITY_EPS_SQ)
        init_pot_c = compute_contact_rayleigh_parallel(
            pos, vel, acc_c, pot_arr, masses, sqrt_masses, inv_masses, alive, grid_head, grid_next,
            min_dist, K_CONTACT, DAMP_PREFACTOR, TANGENTIAL_FRIC_RATIO, hash_size, hash_mask, USE_SINK_STAR
        )
        bake_fn = bake_chunk_parallel
        bake_fn(
            pos.copy(), vel.copy(), acc_g.copy(), acc_c.copy(), pot_arr.copy(),
            px_arr.copy(), py_arr.copy(), pz_arr.copy(),
            masses.copy(), sqrt_masses.copy(), inv_masses.copy(), alive.copy(),
            total_mass, grid_head, grid_next,
            recorded_pos[:1].copy(), recorded_com[:1].copy(), recorded_rpm[:1].copy(),
            recorded_energy[:1].copy(), recorded_ke[:1].copy(), recorded_pe[:1].copy(),
            recorded_ang_mom[:1].copy(), recorded_lin_mom[:1].copy(),
            recorded_star_pos[:1].copy(), recorded_star_radius[:1].copy(),
            recorded_star_mass_pct[:1].copy(), recorded_absorbed[:1].copy(),
            0, 1, G, GRAVITY_EPS_SQ, inv_c_sq, dt, 1, 1, min_dist, K_CONTACT, DAMP_PREFACTOR,
            TANGENTIAL_FRIC_RATIO, r_planet_est, hash_size, hash_mask,
            USE_SINK_STAR, star_radius_arr.copy(), star_m0, STAR_INIT_RADIUS, PARTICLE_RADIUS
        )
    else:
        init_pot_g = compute_gravity_single(pos, acc_g, masses, alive, G, GRAVITY_EPS_SQ)
        if inv_c_sq > 0.0:
            add_1pn_star_cpu(pos, vel, acc_g, masses, alive, G, inv_c_sq, GRAVITY_EPS_SQ)
        init_pot_c = compute_contact_rayleigh_single(
            pos, vel, acc_c, masses, sqrt_masses, inv_masses, alive, grid_head, grid_next,
            min_dist, K_CONTACT, DAMP_PREFACTOR, TANGENTIAL_FRIC_RATIO, hash_size, hash_mask, USE_SINK_STAR
        )
        bake_fn = bake_chunk_single
        bake_fn(
            pos.copy(), vel.copy(), acc_g.copy(), acc_c.copy(), pot_arr.copy(),
            masses.copy(), sqrt_masses.copy(), inv_masses.copy(), alive.copy(),
            total_mass, grid_head, grid_next,
            recorded_pos[:1].copy(), recorded_com[:1].copy(), recorded_rpm[:1].copy(),
            recorded_energy[:1].copy(), recorded_ke[:1].copy(), recorded_pe[:1].copy(),
            recorded_ang_mom[:1].copy(), recorded_lin_mom[:1].copy(),
            recorded_star_pos[:1].copy(), recorded_star_radius[:1].copy(),
            recorded_star_mass_pct[:1].copy(), recorded_absorbed[:1].copy(),
            0, 1, G, GRAVITY_EPS_SQ, inv_c_sq, dt, 1, 1, min_dist, K_CONTACT, DAMP_PREFACTOR,
            TANGENTIAL_FRIC_RATIO, r_planet_est, hash_size, hash_mask,
            USE_SINK_STAR, star_radius_arr.copy(), star_m0, STAR_INIT_RADIUS, PARTICLE_RADIUS
        )

# Record initial t = 0 state (also warms up parallel Numba telemetry kernel)
init_pot = init_pot_g + init_pot_c
record_frame_telemetry_numba(
    pos, vel, masses, alive, total_mass, init_pot, r_planet_est,
    STAR_INIT_RADIUS, USE_SINK_STAR, 0,
    recorded_pos, recorded_com, recorded_rpm, recorded_energy,
    recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
    recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed
)
if not USE_SINK_STAR:
    recorded_rpm[0] = np.float32(init_omega * SIM_OMEGA_TO_RPM)

ram_bytes = (
    recorded_pos.nbytes + recorded_com.nbytes + recorded_rpm.nbytes
    + recorded_energy.nbytes + recorded_ke.nbytes + recorded_pe.nbytes
    + recorded_ang_mom.nbytes + recorded_lin_mom.nbytes
    + recorded_star_pos.nbytes + recorded_star_radius.nbytes
    + recorded_star_mass_pct.nbytes + recorded_absorbed.nbytes
)
ram_mb = ram_bytes / (1024.0 * 1024.0)
backend_label = bh_engine.describe_split() if bh_engine is not None else f"{NUM_BAKE_THREADS}-Thread CPU"
print(f"Scenario [{scenario_raw}]: {scenario_name} | Hash Buckets: {hash_size}")
if USE_SINK_STAR:
    star_pct_0 = 100.0 * masses[0] / total_mass
    print(f"Sink Star: R0={STAR_INIT_RADIUS:.1f} | M_star(t=0)={star_pct_0:.1f}% of system mass | PE_contact(t=0)={init_pot_c:.2e}")
print(f"Solver Backend: {backend_label}")
print(f"Baking {duration_sec:.1f}s ({total_frames} frames) for {n_particles:,} particles ({ram_mb:.1f} MB RAM)...")

bake_start = time.perf_counter()
chunk_size = 60 if bh_engine is not None else (15 if n_particles >= 3000 else 30)
current_frame = 1
ema_fps = 0.0

while current_frame < total_frames:
    steps_now = min(chunk_size, total_frames - current_frame)
    chunk_t0 = time.perf_counter()

    if bh_engine is not None:
        bh_engine.bake_frames(
            recorded_pos, recorded_com, recorded_rpm, recorded_energy,
            recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
            recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed,
            current_frame, steps_now
        )
    elif n_particles >= PARALLEL_THRESHOLD:
        bake_fn(
            pos, vel, acc_g, acc_c, pot_arr, px_arr, py_arr, pz_arr,
            masses, sqrt_masses, inv_masses, alive, total_mass, grid_head, grid_next,
            recorded_pos, recorded_com, recorded_rpm, recorded_energy,
            recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
            recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed,
            current_frame, steps_now, G, GRAVITY_EPS_SQ, inv_c_sq, dt, GRAVITY_SUBSTEPS, CONTACT_SUBSTEPS,
            min_dist, K_CONTACT, DAMP_PREFACTOR, TANGENTIAL_FRIC_RATIO, r_planet_est,
            hash_size, hash_mask, USE_SINK_STAR, star_radius_arr, star_m0, STAR_INIT_RADIUS, PARTICLE_RADIUS
        )
    else:
        bake_fn(
            pos, vel, acc_g, acc_c, pot_arr, masses, sqrt_masses, inv_masses, alive,
            total_mass, grid_head, grid_next,
            recorded_pos, recorded_com, recorded_rpm, recorded_energy,
            recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
            recorded_star_pos, recorded_star_radius, recorded_star_mass_pct, recorded_absorbed,
            current_frame, steps_now, G, GRAVITY_EPS_SQ, inv_c_sq, dt, GRAVITY_SUBSTEPS, CONTACT_SUBSTEPS,
            min_dist, K_CONTACT, DAMP_PREFACTOR, TANGENTIAL_FRIC_RATIO, r_planet_est,
            hash_size, hash_mask, USE_SINK_STAR, star_radius_arr, star_m0, STAR_INIT_RADIUS, PARTICLE_RADIUS
        )

    chunk_dt = max(time.perf_counter() - chunk_t0, 1e-6)
    inst_fps = steps_now / chunk_dt
    ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

    current_frame += steps_now
    pct = 100.0 * current_frame / total_frames
    eta_str = format_duration((total_frames - current_frame) / max(ema_fps, 1e-6))
    print(
        f"\r  Progress: {pct:5.1f}%  ({current_frame}/{total_frames} frames)  |  "
        f"Speed: {ema_fps:6.1f} frames/s  |  ETA: {eta_str}   ",
        end="",
        flush=True,
    )

if bh_engine is not None:
    bh_engine.release()
    bh_engine = None

# Park OpenMP worker threads before Phase 2 OpenGL rendering begins
set_num_threads(1)

total_bake_time = time.perf_counter() - bake_start
if USE_SINK_STAR:
    end_msg = (
        f"Absorbed: {int(recorded_absorbed[-1]):,} particles | "
        f"Final Star Mass: {recorded_star_mass_pct[-1]:.1f}%"
    )
else:
    end_msg = f"Final Core Spin: {float(recorded_rpm[-1]):.1f} RPM"
print(
    f"\nBake complete in {format_duration(total_bake_time)} ({total_bake_time:.2f}s) | "
    f"{end_msg}! Launching {PLAYBACK_FPS} FPS 3D playback + live graphs..."
)


# ==============================================================================
# PHASE 2: HARDWARE-TIMED INTERACTIVE QT OPENGL PLAYBACK + LIVE GRAPHS
# ==============================================================================

if os.name == "nt":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

pv.set_plot_theme("dark")
plotter = BackgroundPlotter(
    window_size=(1580, 820),
    title=f"3D Planetary Formation v14 [{scenario_name}] — [Space] Pause/Play | [R] Restart | [Left/Right] Scrub | [Click Graph] Seek",
    auto_update=False,
)
plotter.set_background("black")

display_pos = np.array(recorded_pos[0], copy=True)
particle_mesh = pv.PolyData(display_pos)
particle_mesh.point_data["colors"] = colors_u8

sphere_mapper = vtkOpenGLSphereMapper()
sphere_mapper.SetInputData(particle_mesh)
sphere_mapper.SetRadius(PARTICLE_RADIUS)
sphere_mapper.SetScalarModeToUsePointFieldData()
sphere_mapper.SelectColorArray("colors")
sphere_mapper.SetColorModeToDirectScalars()

sphere_actor = vtkActor()
sphere_actor.SetMapper(sphere_mapper)
plotter.add_actor(sphere_actor, render=False)

# Dedicated larger sphere actor for the central sink-particle star
star_actor = None
if USE_SINK_STAR:
    star_mesh = pv.Sphere(radius=1.0, theta_resolution=32, phi_resolution=32)
    star_actor = plotter.add_mesh(
        star_mesh,
        color=(1.0, 0.78, 0.22),
        smooth_shading=True,
        ambient=0.55,
        diffuse=0.45,
        specular=0.15,
        render=False,
    )
    sr0 = float(recorded_star_radius[0])
    star_actor.SetPosition(float(recorded_star_pos[0, 0]), float(recorded_star_pos[0, 1]), float(recorded_star_pos[0, 2]))
    star_actor.SetScale(sr0, sr0, sr0)

active_gpu_name = detect_active_gpu(plotter)
hud_actor = vtkTextActor()
hud_actor.GetTextProperty().SetFontFamilyToCourier()
hud_actor.GetTextProperty().SetFontSize(14)
hud_actor.GetTextProperty().SetColor(1.0, 1.0, 1.0)
hud_actor.SetDisplayPosition(14, 14)
plotter.add_actor(hud_actor, render=False)

prev_cx = float(recorded_com[0, 0])
prev_cy = float(recorded_com[0, 1])
prev_cz = float(recorded_com[0, 2])
cam_mult = 2.6 if USE_SINK_STAR else (2.8 if USE_COLLISION_BODIES else 3.8)
initial_cam_dist = max_r_from_com * cam_mult
cam_elev = radians(35.0 if USE_SINK_STAR else (18.0 if USE_COLLISION_BODIES else 30.0))

cam = plotter.camera
cam.focal_point = (prev_cx, prev_cy, prev_cz)
cam.position = (
    prev_cx,
    prev_cy + initial_cam_dist * sin(cam_elev),
    prev_cz + initial_cam_dist * cos(cam_elev),
)
cam.up = (0.0, 1.0, 0.0)
plotter.renderer.ResetCameraClippingRange()

play_idx = 0
paused = False
total_video_sec = total_frames / float(PLAYBACK_FPS)
fps_timer = time.perf_counter()
fps_frames = 0
vtk_points = particle_mesh.GetPoints()

def _scrub_to_frame(target_idx):
    global play_idx, paused
    paused = True
    play_idx = int(min(max(target_idx, 0), total_frames - 1))

telemetry_widget = PhysicsTelemetryWidget(
    recorded_energy, recorded_ke, recorded_pe, recorded_ang_mom, recorded_lin_mom,
    PLAYBACK_FPS, _scrub_to_frame, parent=plotter.app_window
)
telemetry_dock = QtWidgets.QDockWidget("Live Physics Telemetry (Time-Synced)", plotter.app_window)
telemetry_dock.setWidget(telemetry_widget)
telemetry_dock.setFeatures(
    QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
    | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable
)
plotter.app_window.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, telemetry_dock)

def _format_hud(idx, measured_fps, status_tag):
    cur_sec = idx / float(PLAYBACK_FPS)
    cur_real_str = format_phys_time(idx * dt * real_sec_per_sim)
    cur_energy = float(recorded_energy[idx])
    if USE_SINK_STAR:
        metric = f"Absorbed: {int(recorded_absorbed[idx]):,}  |  Star: {recorded_star_mass_pct[idx]:.1f}%"
    else:
        metric = f"Spin: {float(recorded_rpm[idx]):.1f} RPM"
    return (
        f"Mode: {scenario_name} (v14)  |  Particles: {n_particles:,}  |  FPS: {measured_fps:.1f}  |  {metric}  |  [{status_tag}]\n"
        f"Time: {cur_sec:.1f}s / {total_video_sec:.1f}s  |  Real: {cur_real_str} / {total_real_str}  |  E: {cur_energy:.2e}  |  GPU: {active_gpu_name}"
    )

hud_actor.SetInput(_format_hud(0, PLAYBACK_FPS, "PLAYING"))

def _toggle_pause():
    global paused
    paused = not paused

def _restart_video():
    global play_idx
    play_idx = 0

def _step_back():
    global play_idx, paused
    paused = True
    play_idx = (play_idx - 5) % total_frames

def _step_forward():
    global play_idx, paused
    paused = True
    play_idx = (play_idx + 5) % total_frames

plotter.add_key_event("space", _toggle_pause)
plotter.add_key_event("r", _restart_video)
plotter.add_key_event("Left", _step_back)
plotter.add_key_event("Right", _step_forward)

timer = QtCore.QTimer(plotter.app_window)
timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)

def on_playback_tick():
    global play_idx, prev_cx, prev_cy, prev_cz, fps_timer, fps_frames

    if plotter._closed or not plotter.app_window.isVisible():
        timer.stop()
        return

    np.copyto(display_pos, recorded_pos[play_idx])
    vtk_points.Modified()

    if star_actor is not None:
        sr = float(recorded_star_radius[play_idx])
        star_actor.SetPosition(
            float(recorded_star_pos[play_idx, 0]),
            float(recorded_star_pos[play_idx, 1]),
            float(recorded_star_pos[play_idx, 2]),
        )
        star_actor.SetScale(sr, sr, sr)

    telemetry_widget.set_frame(play_idx)

    new_cx = float(recorded_com[play_idx, 0])
    new_cy = float(recorded_com[play_idx, 1])
    new_cz = float(recorded_com[play_idx, 2])
    dx = new_cx - prev_cx
    dy = new_cy - prev_cy
    dz = new_cz - prev_cz

    fp_x, fp_y, fp_z = cam.focal_point
    pos_x, pos_y, pos_z = cam.position
    cam.focal_point = (fp_x + dx, fp_y + dy, fp_z + dz)
    cam.position = (pos_x + dx, pos_y + dy, pos_z + dz)
    prev_cx, prev_cy, prev_cz = new_cx, new_cy, new_cz

    if play_idx % 10 == 0:
        plotter.renderer.ResetCameraClippingRange()

    fps_frames += 1
    now = time.perf_counter()
    if now - fps_timer >= 0.5:
        measured_fps = fps_frames / (now - fps_timer)
        fps_timer = now
        fps_frames = 0
        status_tag = "PAUSED" if paused else "PLAYING"
        hud_actor.SetInput(_format_hud(play_idx, measured_fps, status_tag))

    plotter.render()

    if not paused:
        play_idx = (play_idx + 1) % total_frames

timer.timeout.connect(on_playback_tick)

gc.collect()
gc.disable()
try:
    timer.start(int(round(1000.0 / PLAYBACK_FPS)))
    plotter.app.exec()
finally:
    timer.stop()
    gc.enable()
    if os.name == "nt":
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass

print("Playback closed.")