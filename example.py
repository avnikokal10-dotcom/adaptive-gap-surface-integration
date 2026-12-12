import numpy as np
import sympy as sp
import sweep


def sampleModel(R=1.8, delta=0.8):
    kx, ky, kz = sp.symbols("kx ky kz")

    # d(k) components, the excitation surface 2|d(k)| = omega is built from them
    d = [kx**2 + ky**2 - kz**2 - R**2,
         2*kx*kz + kx**2*kz*delta,
         2*ky*kz + ky**2*kz*delta]

    # every point where d = 0
    kSing = -2 / delta
    nodalPoints = []
    for px in (0.0, kSing):
        for py in (0.0, kSing):
            kz2 = px**2 + py**2 - R**2
            if kz2 > 0:
                for s in (1, -1):
                    nodalPoints.append((px, py, s*np.sqrt(kz2)))

    # every line where d = 0, a function of t in [0, 1] returning an (n, 3) array
    def ring(t):
        return np.column_stack([R*np.cos(2*np.pi*t), R*np.sin(2*np.pi*t), np.zeros_like(t)])

    # starting guesses for the saddle points of 2|d(k)|, one per symmetry copy
    saddleGuesses = [(-2.1118, 0.0, 1.0023), (-2.1118, 0.0, -1.0023),
                     (0.0, -2.1118, 1.0023), (0.0, -2.1118, -1.0023)]

    return sweep.TwoBandModel(
        d, (kx, ky, kz),
        bounds=3*R,                     # half width of the k-space box
        nodalPoints=nodalPoints,
        nodalCurves=[ring],
        saddleGuesses=saddleGuesses,
        alpha=0, eps=2,                 # shift integrand derivative directions, 0 = x, 1 = y, 2 = z
        label=f"R={R}  delta={delta}",
    )


if __name__ == "__main__":
    # omega ranges as (start, stop, count)
    FULL = (0.1, 3.0, 70)
    TIGHT = [(0.20, 0.40, 40), (0.80, 1.00, 40), (1.10, 1.30, 40)]

    model = sampleModel()
    sweep.runAllSweeps(model, FULL, TIGHT)
    sweep.cuspCheck(model)
