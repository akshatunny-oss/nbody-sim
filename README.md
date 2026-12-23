# 3D N-Body Planetary Formation Simulation (v14)

A high-performance, GPU-accelerated 3D N-body astrophysics simulator written in Python. It models protoplanetary accretion, binary fission, planetary collisions, and solar-system-scale orbital mechanics with real-time synchronized physics telemetry.

---

## Features

* **4 Built-In Astrophysical Scenarios**
  1. **2-Planet Binary Formation** — Bar-fission split of a rotating cloud into a binary system.
  2. **Planet with Moons / Ring** — Smooth central sphere with orbiting satellites and ring debris.
  3. **Solar System-Like (Sink Star + 1PN)** — Massive momentum-conserving sink star at the origin, Keplerian protoplanetary disk spawned outside the fluid Roche limit, and **1st-order Post-Newtonian (1PN) general relativistic gravity** near the star.
  4. **Oblique Planetary Collision (30/70 – 70/30)** — Giant-impact simulation between two packed spheres with customizable mass ratio, color-coded for debris mixing and moon formation.

* **GPU-Resident Gravity Engine (`O(N log N)`)**
  * Uses a **64-bit Morton Z-Order Linear Bounding Volume Hierarchy (LBVH)** Barnes-Hut tree built completely in VRAM with zero host sync during substeps.
  * Exact 3D AABBs, Plummer-softened gravity, and mixed FP32/FP64 precision for speed and stability.
  * Automatic multi-threaded **Numba CPU fallback** when CuPy/CUDA is unavailable.

* **Soft-Sphere Contact & Damping**
  * Dynamic-sized VRAM atomic 3D spatial-hash grid for `O(N)` neighbor lookup.
  * Hookean elastic repulsion with normal and tangential Rayleigh damping.

* **True Physical Time Scale Mapping**
  * Keeps `G = 0.05` internally for GPU speed and `float32` safety, while mapping dimensionless simulation units to real SI time in the console and HUD:
    * Cases 1 & 2: `1 M_earth, R_earth`
    * Case 3: `1 M_sun, 30 AU disk`
    * Case 4: `1.1 M_earth, R_earth`

* **Interactive 3D Playback & Live Telemetry**
  * Hardware-timed 30 FPS OpenGL rendering (`pyvista` + `vtkOpenGLSphereMapper`).
  * Docked, time-synced Qt telemetry graphs tracking **Total Energy (E)**, **Kinetic (KE) & Potential (PE)** energy, **Angular Momentum (|L|)**, and **Linear Momentum (|P|)**.

---

## Requirements

* **Python 3.9+**
* **NVIDIA GPU with CUDA** (recommended for CuPy Barnes-Hut acceleration; falls back to CPU automatically)

### Python Libraries
* `numpy` — Array math and initial state generation
* `numba` — Multi-threaded CPU fallback physics and parallel telemetry packing
* `pyvista` — 3D mesh handling and rendering
* `pyvistaqt` — Qt-integrated background 3D plotter
* `qtpy` — Qt abstraction layer (requires a Qt backend such as `PyQt5`, `PyQt6`, or `PySide6`)
* `vtk` — OpenGL sphere rendering and HUD text actors
* `cupy` *(optional, GPU acceleration)* — CUDA kernels matching your installed CUDA version (e.g., `cupy-cuda12x`)


## Notes on improvement
Personally I am not satisfied by this version especially in regards to planetary collision part which could use improvements.

Also have temporarily added a frictional force just to decrease the revolutions of the planets formed due to their angular momentum increasing to such high values that cause them to start braking appart.

The calculation of total energy just takes into account of potential and kinetic and the loss of energy that can be seen is due to the loss due to the collisions, but in the solar system simulation when the particals fall into the star and getting deleted the math as it stands causes the total energy calculation to rise even though in practice it is not the case (this does not effect the simulation directly it only impacts the graphs that are made).
