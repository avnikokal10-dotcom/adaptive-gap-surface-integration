# Adaptive Constant-Gap Surface Integration

This script computes the joint density of states (JDOS) and a sigma integral over the excitation surface 2|d(k)| = ω in 3D k-space for a two-band model h(k) = d(k) · σ. It also plots ASL = sigma / JDOS. A uniform grid needs a huge mesh near the points and lines where d = 0, so the grid resolution is refined locally and follows ω.

`sweep.py` is the generic code and does not depend on any particular surface. The surface is defined in `example.py`, which holds a sample nodal-ring semimetal with four Weyl points. Copy it to try a new surface.

## How It Works

For each ω the script:

1. Extracts the surface 2|d(k)| = ω with marching cubes
2. Refines the grid in small boxes around every point where d = 0 and along every line where d = 0, with box size and resolution set from the singular values of the Jacobian of d
3. Covers the rest of the box with a coarse grid
4. Integrates sigma and JDOS over the surface triangles with a 7-point rule

Each triangle is kept only in the first box that contains its centroid, so nothing is counted twice. Every sweep also runs plain uniform grids (`UNIFORM_RES`) for comparison.

The cusp check adds fine grids around the saddle points of the gap and compares sigma near ω_c with and without them.

## Getting Started

Install the required packages (Python 3.12 or newer):

```
pip install -r requirements.txt
```

Then run the sample surface:

```
python example.py
```

This runs the full and tight sweeps, then the cusp check, and takes several minutes. Importing the modules does not start anything, so you can also call pieces directly:

```python
import sweep, example
model = example.sampleModel()
sweep.cuspCheck(model)
```

## Using a Different Surface

Copy `example.py` and edit `sampleModel()` and the omega ranges under `__main__`.

| What to provide | Notes |
| --- | --- |
| d(k) | Three expressions in `kx, ky, kz`. The excitation surface 2\|d(k)\| = ω and all derivatives are built from them automatically |
| `bounds` | Half width of the k-space box. It must contain the whole surface for every ω you sweep |
| `nodalPoints` | Every point where d = 0. Empty list if none |
| `nodalCurves` | Every line where d = 0, each a function of t from 0 to 1 returning an (n, 3) array. Empty list if none |
| `saddleGuesses` | Starting guesses for the saddle points of 2\|d(k)\|, one per symmetry copy. Only needed for the cusp check |
| `alpha`, `eps` | Derivative directions of the shift integrand (0 = x, 1 = y, 2 = z) |
| `FULL`, `TIGHT` | Omega ranges to sweep |

The nodal points and curves are not found automatically. If one is missing, the surface near it will be under-resolved.

A minimal example, an anisotropic Weyl point:

```python
import sympy as sp
import sweep

kx, ky, kz = sp.symbols("kx ky kz")
model = sweep.TwoBandModel(
    [kx, 2*ky, 3*kz], (kx, ky, kz),
    bounds=3,
    nodalPoints=[(0, 0, 0)],
)
sigma, jdos = sweep.totals(model, sweep.patchedTri(model, 1.0))
```

For this model the exact JDOS is π ω² / 12 = 0.2618, and the script gives 0.2612.

## Output

Files are written to the working directory:

* `sweep data <tag>.csv`: ω, dynamic sigma and JDOS, uniform-grid sigma and JDOS
* `sweep <tag>.png`: JDOS, sigma and ASL, dynamic vs uniform grids
* `cusp fine.png`: fine sweep around ω_c with the saddle patches

## Settings

Grid and patch settings are constants at the top of `sweep.py`. If your surface has a very different size, check `PATCH_MIN`, `POINT_PATCH_MAX`, `CURVE_PAD_MAX`, `SADDLE_HALF` and `SADDLE_H`, since those are absolute lengths in k-space. Set `SHOW = False` to stop images from displaying.

## Notes

* The uniform-grid ("old") sigma can be huge or noisy near the singular points, which is the problem the patched grid fixes. Compare against the dynamic curve, not the other way around.
* The model must fit in a finite box. Surfaces that wrap around a periodic Brillouin zone are not handled.
* Tested on Python 3.13 with the versions pinned in `requirements.txt`.
