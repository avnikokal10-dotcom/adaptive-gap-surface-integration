import numpy as np
import sympy as sp
from scipy.optimize import fsolve
from skimage import measure
import matplotlib.pyplot as plt

EPS = 1e-14

GLOBAL_RES = 100        # coarse grid for the whole box
POINTS_PER_BLOB = 8     # grid points across the thinnest part of the surface near a nodal point
BOX_FACTOR = 3.0        # patch half width = BOX_FACTOR * largest blob radius
CURVE_PTS = 5           # grid points across the thinnest part of the tube around a nodal curve
CURVE_PAD = 1.6         # curve patch padding = CURVE_PAD * largest tube radius
CURVE_MAX_SEG = 96
MAX_VOX = 6e6           # cap on voxels per patch

# lengths in k-space units, rescale them for surfaces of a different size
PATCH_MIN = 0.05
POINT_PATCH_MAX = 1.0
CURVE_PAD_MAX = 0.8
SADDLE_HALF = 0.3       # half width of each saddle box
SADDLE_H = 0.006        # grid spacing inside each saddle box
UNIFORM_RES = (100, 160)
SHOW = True

GQ_BARY = np.array([[1/3, 1/3, 1/3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6],
                    [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
GQ_W = np.array([0.225, 0.125, 0.125, 0.125, 0.066667, 0.066667, 0.066667])
GQ_W = GQ_W / GQ_W.sum()


class TwoBandModel:
    # h(k) = d(k) . sigma, so the excitation surface is 2|d(k)| = omega
    def __init__(self, dExprs, k, bounds, nodalPoints, nodalCurves=(), saddleGuesses=(),
                 alpha=0, eps=2, label=""):
        self.bounds = bounds
        self.alpha, self.eps = alpha, eps
        self.label = label
        dExprs = [sp.sympify(e) for e in dExprs]
        self._d = [sp.lambdify(k, e, "numpy") for e in dExprs]
        self._dk = [[sp.lambdify(k, sp.diff(e, kj), "numpy") for e in dExprs] for kj in k]
        self._d2 = [sp.lambdify(k, sp.diff(e, k[alpha], k[eps]), "numpy") for e in dExprs]

        self.nodalPoints = np.asarray(nodalPoints, dtype=float).reshape(-1, 3)
        self.nodalCurves = list(nodalCurves)
        self.curveSV = [self.curveSingularValues(c) for c in self.nodalCurves]
        self.curveLen = [self.curveLength(c) for c in self.nodalCurves]

        self.saddles = np.array([fsolve(self.gapGrad, g, xtol=1e-14) for g in saddleGuesses]).reshape(-1, 3)
        energies = sorted(float(self.gap(*p)) for p in self.saddles)
        self.criticalOmegas = [e for i, e in enumerate(energies) if i == 0 or e - energies[i-1] > 1e-6]
        n = int(np.ceil(2 * SADDLE_HALF / SADDLE_H)) + 1
        self.saddlePatches = [(tuple(p - SADDLE_HALF), tuple(p + SADDLE_HALF), (n,)*3) for p in self.saddles]

    @staticmethod
    def _stack(funcs, kx, ky, kz):
        shape = np.broadcast(kx, ky, kz).shape
        return np.array([np.broadcast_to(f(kx, ky, kz), shape) for f in funcs], dtype=float)

    def d(self, kx, ky, kz):
        return self._stack(self._d, kx, ky, kz)

    def dd(self, j, kx, ky, kz):
        return self._stack(self._dk[j], kx, ky, kz)

    def d2(self, kx, ky, kz):
        return self._stack(self._d2, kx, ky, kz)

    def gap(self, kx, ky, kz):
        return 2 * np.sqrt(sum(f(kx, ky, kz)**2 for f in self._d))

    def jacobian(self, p):
        return np.column_stack([self.dd(j, *p) for j in range(3)])

    def gapGrad(self, p):
        return 2 * self.jacobian(p).T @ self.d(*p)

    def singularValues(self, p):
        return np.linalg.svd(self.jacobian(p), compute_uv=False)

    def curveSingularValues(self, curve):
        # the tangent is a null direction, so only the two transverse values count
        smin, smax = np.inf, 0.0
        for p in curve(np.linspace(0, 1, 721)):
            s = self.singularValues(p)
            smin = min(smin, s[1])
            smax = max(smax, s[0])
        return smin, smax

    @staticmethod
    def curveLength(curve):
        return np.linalg.norm(np.diff(curve(np.linspace(0, 1, 20001)), axis=0), axis=1).sum()

    def gradDNorm(self, kx, ky, kz):
        dvec = self.d(kx, ky, kz)
        dhat = dvec / np.maximum(np.linalg.norm(dvec, axis=0), EPS)
        g = [np.sum(dhat * self.dd(j, kx, ky, kz), axis=0) for j in range(3)]
        return np.sqrt(g[0]**2 + g[1]**2 + g[2]**2)

    def shiftIntegrand(self, kx, ky, kz):
        dvec = self.d(kx, ky, kz)
        dn = np.maximum(np.linalg.norm(dvec, axis=0), EPS)
        depsD = self.dd(self.eps, kx, ky, kz)
        cross1 = np.cross(self.d2(kx, ky, kz), depsD, axis=0)
        cross2 = np.cross(self.dd(self.alpha, kx, ky, kz), depsD, axis=0)
        term1 = -np.sum(dvec * cross1, axis=0) / (4 * dn**3)
        term2 = np.sum(dvec * depsD, axis=0) * np.sum(dvec * cross2, axis=0) / (4 * dn**5)
        return term1 + term2

    def sigmaIntegrand(self, kx, ky, kz):
        return self.shiftIntegrand(kx, ky, kz) / (2.0 * np.maximum(self.gradDNorm(kx, ky, kz), EPS))

    def jdosIntegrand(self, kx, ky, kz):
        return 1.0 / (2.0 * np.maximum(self.gradDNorm(kx, ky, kz), EPS))


def surfaceOnBox(m, omega, lo, hi, res):
    axes = [np.linspace(lo[i], hi[i], res[i]) for i in range(3)]
    KX, KY, KZ = np.meshgrid(*axes, indexing='ij', sparse=True)
    gap = m.gap(KX, KY, KZ)
    if gap.min() > omega or gap.max() < omega:
        return None, None
    sp_ = tuple((hi[i] - lo[i]) / (res[i] - 1) for i in range(3))
    try:
        verts, faces, _, _ = measure.marching_cubes(gap, level=omega, spacing=sp_)
    except (ValueError, RuntimeError):
        return None, None
    return verts + np.array(lo), faces

def triFromMesh(v, f):
    return v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]

def concatTri(parts):
    parts = [p for p in parts if p is not None and len(p[0]) > 0]
    if not parts:
        return None
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

def uniformTri(m, omega, res):
    v, f = surfaceOnBox(m, omega, (-m.bounds,)*3, (m.bounds,)*3, (res,)*3)
    if v is None:
        return None
    return triFromMesh(v, f)

def triAreas(T):
    v0, v1, v2 = T
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

def triCentroids(T):
    return (T[0] + T[1] + T[2]) / 3

def triValues(fn, T):
    v0, v1, v2 = T
    out = np.zeros(len(v0))
    for (a, b, c), w in zip(GQ_BARY, GQ_W):
        pts = a*v0 + b*v1 + c*v2
        out += w * fn(pts[:, 0], pts[:, 1], pts[:, 2])
    return out * triAreas(T)

def totals(m, T):
    if T is None:
        return np.nan, np.nan
    return triValues(m.sigmaIntegrand, T).sum(), triValues(m.jdosIntegrand, T).sum()


def gridRes(ext, h):
    h = max(h, (np.prod(ext) / MAX_VOX) ** (1/3))
    return tuple(int(np.ceil(e / h)) + 1 for e in ext)

def buildPatches(m, omega, useSaddles=False):
    patches = list(m.saddlePatches) if useSaddles else []
    for p in m.nodalPoints:
        s = m.singularValues(p)
        rhoMin = omega / (2 * s[0])
        rhoMax = omega / (2 * max(s[-1], EPS))
        half = min(max(BOX_FACTOR * rhoMax, PATCH_MIN), POINT_PATCH_MAX)
        res = gridRes(np.full(3, 2*half), rhoMin / POINTS_PER_BLOB)
        patches.append((p - half, p + half, res))

    for curve, (smin, smax), length in zip(m.nodalCurves, m.curveSV, m.curveLen):
        rhoMin = omega / (2 * smax)
        rhoMax = omega / (2 * max(smin, EPS))
        pad = min(max(CURVE_PAD * rhoMax, PATCH_MIN), CURVE_PAD_MAX)
        nSeg = int(np.clip(np.ceil(length / (2*pad)), 8, CURVE_MAX_SEG))
        for k in range(nSeg):
            pts = curve(np.linspace(k/nSeg, (k+1)/nSeg, 9))
            lo = pts.min(axis=0) - pad
            hi = pts.max(axis=0) + pad
            res = gridRes(hi - lo, rhoMin / CURVE_PTS)
            patches.append((lo, hi, res))
    return patches

def inBox(c, lo, hi):
    return np.all((c >= np.asarray(lo)) & (c < np.asarray(hi)), axis=1)

def patchedTri(m, omega, useSaddles=False):
    parts = []
    boxes = []
    # a triangle belongs to the first patch box holding its centroid (saddle boxes are listed first),
    # the coarse grid gets the rest
    for lo, hi, res in buildPatches(m, omega, useSaddles):
        v, f = surfaceOnBox(m, omega, lo, hi, res)
        if v is not None:
            T = triFromMesh(v, f)
            c = triCentroids(T)
            keep = inBox(c, lo, hi)
            for plo, phi in boxes:
                keep &= ~inBox(c, plo, phi)
            parts.append(tuple(t[keep] for t in T))
        boxes.append((lo, hi))
    v, f = surfaceOnBox(m, omega, (-m.bounds,)*3, (m.bounds,)*3, (GLOBAL_RES,)*3)
    if v is not None:
        T = triFromMesh(v, f)
        c = triCentroids(T)
        keep = np.ones(len(c), dtype=bool)
        for plo, phi in boxes:
            keep &= ~inBox(c, plo, phi)
        parts.append(tuple(t[keep] for t in T))
    return concatTri(parts)


def showImage(fileName):
    try:
        from IPython import get_ipython
        from IPython.display import display, Image
        if get_ipython() is not None:
            display(Image(filename=fileName))
            return
    except ImportError:
        pass
    print(f"saved {fileName}")


def runSweep(m, omegas, tag):
    rows = []
    for om in omegas:
        sP, jP = totals(m, patchedTri(m, om))
        sU, jU = [], []
        for r in UNIFORM_RES:
            s, j = totals(m, uniformTri(m, om, r))
            sU.append(s)
            jU.append(j)
        rows.append([om, sP, jP] + sU + jU)
        print(f"{tag} omega={om:.4f} dynamic sigma={sP:.4f} jdos={jP:.4f} old sigma={['%.3f' % x for x in sU]}", flush=True)
    data = np.array(rows)
    header = "omega,sigmaDynamic,jdosDynamic," + ",".join(f"sigmaOld{r}" for r in UNIFORM_RES) + "," + ",".join(f"jdosOld{r}" for r in UNIFORM_RES)
    np.savetxt(f"sweep data {tag}.csv", data, delimiter=",", header=header, comments="")
    return data


def plotSweep(m, data, tag, title):
    om = data[:, 0]
    sP, jP = data[:, 1], data[:, 2]
    nU = len(UNIFORM_RES)
    sU = data[:, 3:3+nU]
    jU = data[:, 3+nU:3+2*nU]
    asl = np.where(jP > 0, sP / jP, np.nan)

    _, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    axes[0].plot(om, jP, color='darkorange', label='dynamic')
    for k, r in enumerate(UNIFORM_RES):
        axes[0].plot(om, jU[:, k], '--', alpha=0.7, label=f'old res {r}')
    axes[0].set_ylabel("JDOS")
    axes[0].legend()
    axes[0].set_title(title)

    axes[1].plot(om, sP, color='purple')
    axes[1].axhline(0, color='k', lw=0.6)
    axes[1].set_ylabel("sigma (dynamic)")

    axes[2].plot(om, sP, color='purple', label='dynamic')
    for k, r in enumerate(UNIFORM_RES):
        axes[2].plot(om, np.clip(sU[:, k], -5, 5), '--', alpha=0.7, label=f'old res {r}')
    axes[2].axhline(0, color='k', lw=0.6)
    axes[2].set_ylabel("sigma: dynamic vs old")
    axes[2].legend()

    axes[3].plot(om, asl, color='darkgreen')
    axes[3].axhline(0, color='k', lw=0.6)
    axes[3].set_ylabel("ASL = sigma / JDOS (dynamic)")
    axes[3].set_xlabel("omega")

    for oc in m.criticalOmegas:
        if om.min() <= oc <= om.max():
            for ax in axes:
                ax.axvline(oc, color='gray', ls=':', lw=1)
    plt.tight_layout()
    fileName = f"sweep {tag}.png"
    plt.savefig(fileName, dpi=130)
    plt.close()
    if SHOW:
        showImage(fileName)


def runAllSweeps(m, full, tight):
    d = runSweep(m, np.linspace(*full), "full")
    plotSweep(m, d, "full", f"full sweep  {m.label}  dynamic vs old")
    for lo, hi, n in tight:
        tag = f"{lo} to {hi}"
        d = runSweep(m, np.linspace(lo, hi, n), tag)
        plotSweep(m, d, tag, f"tight sweep omega {lo} to {hi}")


def cuspCheck(m, omegaC=None):
    if omegaC is None:
        omegaC = m.criticalOmegas[0]
    print(f"omega_c = {omegaC:.5f}")
    print("omega      sigma(no saddle patch)  sigma(saddle patch)   jdos(no)   jdos(saddle)")
    for off in (-0.05, -0.02, -0.01, -0.004, -0.001, 0.001, 0.004, 0.01, 0.02, 0.05):
        om = omegaC + off
        a = totals(m, patchedTri(m, om))
        b = totals(m, patchedTri(m, om, useSaddles=True))
        print(f"{om:.4f}   {a[0]:10.4f}            {b[0]:10.4f}        {a[1]:8.4f}   {b[1]:8.4f}", flush=True)

    offs = np.logspace(-3, -1, 16)
    om2 = omegaC + np.concatenate([-offs[::-1], offs])
    res2 = np.array([totals(m, patchedTri(m, o, useSaddles=True)) for o in om2])
    sig2, jd2 = res2[:, 0], res2[:, 1]

    _, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(om2, jd2, 'o-', ms=4, color='darkorange')
    axes[0].set_ylabel("JDOS (dynamic + saddle patches)")
    axes[0].set_title(f"fine sweep around omega_c = {omegaC:.4f}")
    axes[1].plot(om2, sig2, 'o-', ms=4, color='purple')
    axes[1].set_ylabel("sigma (dynamic + saddle patches)")
    axes[1].set_xlabel("omega")
    for ax in axes:
        ax.axvline(omegaC, color='gray', ls=':', lw=1)
    plt.tight_layout()
    plt.savefig("cusp fine.png", dpi=130)
    plt.close()
    if SHOW:
        showImage("cusp fine.png")
