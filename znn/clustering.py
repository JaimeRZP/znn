"""
Spatial (clustering) term of the copula: galaxies close on the sky and in F's prediction have correlated redshift
errors, because they belong to the same structures. The copula's normal scores get a term

    Corr_spatial(g_j, g_k) = rho exp(-theta_jk^2 / 2 sigma_theta^2) exp(-Delta_jk^2 / 2 sigma_dz^2),

theta_jk the angular separation (here the chord between the unit vectors on the sphere, equal to the angle on small
scales) and Delta_jk = |log(1 + z_F,j) - log(1 + z_F,k)| the separation of F's predictions: a single Gaussian in
(sky position, log(1 + z_F)), so a valid (positive definite) kernel.

Sampling: the term is a Gaussian random field with unit variance (times sqrt(rho)), drawn as random Fourier features,
f(x) = sqrt(2 / M) sum_m cos(omega_m . x + b_m), omega_m ~ N(0, Sigma^-1), b_m ~ U(0, 2 pi): for random omega and
b, E[f(x) f(y)] is exactly the kernel, whatever M (M sets how Gaussian f is), and the cost is linear in the number of
objects.

Fitting: the pair correlation of the PIT normal scores (divided by their standard deviation, and centred in thin
slices of log(1 + z_F) so that a bias of the p(z) that depends on z_F does not count), measured with TreeCorr between
slices (offset n gives Delta ~ n x slice width) in bins of theta, is fitted by the kernel plus one free constant per
slice offset (the integral constraint of the centring, and any correlation that does not depend on theta). The
widths are found on a grid, the amplitude (>= 0) and constants by bounded least squares at each grid point.

An optional extension: it needs TreeCorr (``pip install "znn[clustering]"``; numexpr, if installed, speeds up the
sampling). znn.copula loads it only if TreeCorr is installed, and the rest of znn works without it.
"""

import numpy as np
import treecorr
from scipy.optimize import lsq_linear

__all__ = ["spatial_kernel", "fit_clustering", "measure_pair_correlations"]

ARCSEC = np.pi / (180 * 3600)

# A fitted clustering term is a plain dict (stored in the copula under "clustering"):
#   rho           amplitude: the variance of g_j taken by the spatial term
#   sigma_theta   angular width, arcsec
#   sigma_dz      width in log(1 + z_F)
#   n_features    random Fourier features per draw
#   measurement   what it was fitted on: theta (arcsec, mean separation per bin), dlog (slice offsets x width), xi,
#                 npairs, slice_width; and chi2 / n_cells of the fit


def unit_vectors(ra, dec):
    """Unit vectors on the sphere of positions in degrees, shape (N, 3)."""
    ra, dec = np.deg2rad(np.asarray(ra, dtype=np.float64)), np.deg2rad(np.asarray(dec, dtype=np.float64))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)


def spatial_kernel(theta, dlog, rho, sigma_theta, sigma_dz):
    """The kernel at angular separations theta (arcsec) and separations dlog of log(1 + z_F) (broadcast)."""
    theta, dlog = np.asarray(theta, dtype=np.float64), np.asarray(dlog, dtype=np.float64)
    return rho * np.exp(-0.5 * (theta / sigma_theta) ** 2) * np.exp(-0.5 * (dlog / sigma_dz) ** 2)


def _scaled_coords(vec, mu, sigma_theta, sigma_dz):
    """(N, 4) coordinates, scaled so that the kernel is rho exp(-|x_j - x_k|^2 / 2)."""
    return np.concatenate([vec / (sigma_theta * ARCSEC), np.asarray(mu, dtype=np.float64)[:, None] / sigma_dz], axis=1)


def draw_features(clustering, n_draws, rng):
    """The random Fourier features of n_draws realisations: omega (n_draws, M, 4), b (n_draws, M)."""
    m = int(clustering["n_features"])
    return rng.standard_normal((n_draws, m, 4)), rng.uniform(0, 2 * np.pi, (n_draws, m))


def spatial_field(clustering, vec, mu, features):
    """
    sqrt(rho) f(x_j) of every object (rows) and draw (columns), for unit vectors vec (N, 3) and F's predictions
    mu = log(1 + z_F) (N,), from the features of draw_features.
    """
    omega, b = features
    n_draws, m, _ = omega.shape
    x = _scaled_coords(vec, mu, clustering["sigma_theta"], clustering["sigma_dz"])
    amp = np.sqrt(clustering["rho"] * 2.0 / m)
    out = np.empty((len(mu), n_draws))
    for d in range(n_draws):
        # the phases in float64 (they reach ~1e4 rad), their cosines in float32
        out[:, d] = amp * _cos_sum((x @ omega[d].T + b[d]).astype(np.float32))
    return out


def _cos_sum(phase):
    """sum over the last axis of cos(phase): with numexpr (multithreaded) if it is installed."""
    try:
        import numexpr
    except ImportError:
        return np.cos(phase).sum(axis=1, dtype=np.float64)
    return numexpr.evaluate("cos(phase)").sum(axis=1, dtype=np.float64)


# --- measurement and fit ------------------------------------------------------------------------------------------


def _centred_scores(u, mu, slice_width):
    """u minus its mean in slices of mu of slice_width, and the slice index of every object."""
    s = np.floor(np.asarray(mu) / slice_width).astype(np.int64)
    s -= s.min()
    sums = np.bincount(s, weights=u)
    counts = np.bincount(s)
    return u - (sums / np.maximum(counts, 1))[s], s


def measure_pair_correlations(ra, dec, mu, u, slice_width=0.005, max_offset=50, min_sep=3.0, max_sep=3600.0,
                              nbins=12, min_slice=20, bin_slop=0.1):
    """
    xi[n, t] = <u_j u_k> over pairs in slices of log(1 + z_F) offset by n (n = 0: the same slice) and in angular bin
    t, with u centred in each slice; and npairs[n, t].

    Returns dict(theta (nbins,) mean separation in arcsec, offsets (max_offset + 1,), slice_width, xi, npairs).
    """
    u, s = _centred_scores(np.asarray(u, dtype=np.float64), mu, slice_width)
    cfg = dict(min_sep=min_sep, max_sep=max_sep, nbins=nbins, sep_units="arcsec", bin_slop=bin_slop)
    n_slices = s.max() + 1
    cats = []
    for i in range(n_slices):
        m = s == i
        cats.append(treecorr.Catalog(ra=ra[m], dec=dec[m], k=u[m], ra_units="deg", dec_units="deg")
                    if m.sum() >= min_slice else None)
    wsum = np.zeros((max_offset + 1, nbins))
    npairs = np.zeros((max_offset + 1, nbins))
    rsum = np.zeros(nbins)
    for n in range(max_offset + 1):
        for i in range(n_slices - n):
            c1, c2 = cats[i], cats[i + n]
            if c1 is None or c2 is None:
                continue
            kk = treecorr.KKCorrelation(**cfg)
            kk.process(c1) if n == 0 else kk.process(c1, c2)
            wsum[n] += kk.xi * kk.npairs
            npairs[n] += kk.npairs
            rsum += kk.meanr * kk.npairs
    theta = rsum / np.maximum(npairs.sum(axis=0), 1)
    xi = np.divide(wsum, npairs, out=np.zeros_like(wsum), where=npairs > 0)
    return dict(theta=theta, offsets=np.arange(max_offset + 1), slice_width=slice_width, xi=xi, npairs=npairs)


def _offset_kernel_dz(offsets, slice_width, sigma_dz, n_quad=33):
    """exp(-Delta^2 / 2 sigma_dz^2) averaged over the separations of pairs in two slices offset by n."""
    w = slice_width
    out = np.empty(len(offsets))
    for i, n in enumerate(offsets):
        if n == 0:  # two uniform points in one slice: density 2 (w - D) / w^2 on [0, w]
            d = np.linspace(0, w, n_quad)
            p = 2 * (w - d) / w**2
        else:  # triangular on [(n - 1) w, (n + 1) w], peaked at n w
            d = np.linspace((n - 1) * w, (n + 1) * w, n_quad)
            p = 1 - np.abs(d - n * w) / w
        g = np.exp(-0.5 * (d / sigma_dz) ** 2)
        out[i] = np.trapezoid(g * p, d) / np.trapezoid(p, d)
    return out


def _fit_on_grid(meas, sigma_theta_grid, sigma_dz_grid, floor):
    """Best widths on the grids and their amplitude and constants, by bounded least squares at each grid point."""
    xi, npairs, theta, offsets = meas["xi"], meas["npairs"], meas["theta"], meas["offsets"]
    ok = npairs > 0
    sig = np.sqrt(1.0 / np.maximum(npairs, 1) + floor**2)[ok]
    y = xi[ok] / sig
    n_off = len(offsets)
    const = np.zeros((n_off, len(theta), n_off))
    const[np.arange(n_off), :, np.arange(n_off)] = 1.0  # one constant per offset
    const = const[ok] / sig[:, None]
    lower = np.r_[0.0, np.full(n_off, -np.inf)]
    upper = np.full(1 + n_off, np.inf)
    best = None
    for sdz in sigma_dz_grid:
        kdz = _offset_kernel_dz(offsets, meas["slice_width"], sdz)
        for s in sigma_theta_grid:
            col = (kdz[:, None] * np.exp(-0.5 * (theta / s) ** 2)[None, :])[ok] / sig
            A = np.column_stack([col, const])
            res = lsq_linear(A, y, bounds=(lower, upper), method="bvls")
            chi2 = float(np.sum((A @ res.x - y) ** 2))
            if best is None or chi2 < best[0]:
                best = (chi2, float(s), float(sdz), float(res.x[0]), res.x[1:].copy())
    chi2, s, sdz, rho, c = best
    return dict(rho=rho, sigma_theta=s, sigma_dz=sdz, constants=c, chi2=chi2, n_cells=int(ok.sum()))


def fit_clustering(ra, dec, mu, u, slice_width=0.005, max_offset=50, n_features=256, floor=1e-3,
                   sigma_theta_grid=None, sigma_dz_grid=None, rho_max=None, **measure_kwargs):
    """
    Fit the spatial term on objects at positions ra, dec (degrees) with F's predictions mu = log(1 + z_F) and PIT
    normal scores u (already divided by their standard deviation): measure_pair_correlations, then the kernel, its
    widths on grids (by default sigma_theta 3"-30', sigma_dz 0.002-0.2).
    floor: added in quadrature to the shot noise 1 / sqrt(npairs) of every cell (cosmic variance, binning).
    rho_max: if given, the amplitude is capped at it.

    Returns the clustering dict (see the top of the module).
    """
    ra, dec, mu, u = (np.asarray(a, dtype=np.float64) for a in (ra, dec, mu, u))
    meas = measure_pair_correlations(ra, dec, mu, u, slice_width=slice_width, max_offset=max_offset, **measure_kwargs)
    if sigma_theta_grid is None:
        sigma_theta_grid = np.geomspace(3, 1800, 18)
    if sigma_dz_grid is None:
        sigma_dz_grid = np.geomspace(0.002, 0.2, 21)
    fit = _fit_on_grid(meas, np.asarray(sigma_theta_grid), np.asarray(sigma_dz_grid), floor)
    rho = fit["rho"] if rho_max is None else min(fit["rho"], float(rho_max))
    meas.update(constants=fit["constants"], chi2=fit["chi2"], n_cells=fit["n_cells"])
    return dict(rho=rho, sigma_theta=fit["sigma_theta"], sigma_dz=fit["sigma_dz"], n_features=int(n_features),
                measurement=meas)
