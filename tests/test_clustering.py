"""Tests of the copula's spatial (clustering) term."""

import numpy as np
import pytest
from scipy import stats

treecorr = pytest.importorskip("treecorr")  # the clustering term is an optional extension

from znn import clustering as cl  # noqa: E402
from znn.copula import _fit_copula, _pca_basis, _sample, fit_copula, sample_redshifts  # noqa: E402
from znn.qp_output import DEFAULT_ZMAX, pz_cdf  # noqa: E402

NU = 5.0
SPATIAL = dict(rho=0.25, sigma_theta=60.0, sigma_dz=0.03, n_features=256)


def _latent_points(n, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    phi = np.maximum(rng.standard_normal((n, dim)) @ rng.standard_normal((dim, dim)), 0.0)
    phi[:, :3] = 0.0
    return phi


def _sky(n, size_deg=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return 10 + size_deg * rng.uniform(size=n), -30 + size_deg * rng.uniform(size=n)


def test_kernel_is_a_gaussian_in_angle_and_redshift():
    k = cl.spatial_kernel([0, 60, 120], [0, 0, 0.03], **{k: SPATIAL[k] for k in ("rho", "sigma_theta", "sigma_dz")})
    np.testing.assert_allclose(k, [0.25, 0.25 * np.exp(-0.5), 0.25 * np.exp(-2) * np.exp(-0.5)])


def test_unit_vectors_give_the_angle_on_small_scales():
    v = cl.unit_vectors([10.0, 10.0 + 60 / 3600 / np.cos(np.deg2rad(-30))], [-30.0, -30.0])
    assert np.linalg.norm(v[0] - v[1]) / cl.ARCSEC == pytest.approx(60.0, rel=1e-3)


def test_field_has_the_kernel_as_covariance():
    """Over many draws the field has variance rho and the kernel as covariance between objects."""
    ra = np.array([10.0, 10.0, 10.0, 10.0])
    dec = -30 + np.array([0, 20, 200, 0]) / 3600
    mu = np.array([0.5, 0.5, 0.5, 0.53])
    vec = cl.unit_vectors(ra, dec)
    f = cl.spatial_field(SPATIAL, vec, mu, cl.draw_features(SPATIAL, 20000, np.random.default_rng(0)))
    cov = f @ f.T / f.shape[1]
    theta = np.linalg.norm(vec[:, None] - vec[None], axis=-1) / cl.ARCSEC
    dlog = np.abs(mu[:, None] - mu[None])
    expected = cl.spatial_kernel(theta, dlog, SPATIAL["rho"], SPATIAL["sigma_theta"], SPATIAL["sigma_dz"])
    np.testing.assert_allclose(cov, expected, atol=0.012)
    assert stats.kstest(f[0] / np.sqrt(0.25), "norm").pvalue > 1e-3  # 256 features: Gaussian enough


def test_marginals_are_each_objects_pz_with_clustering():
    n = 6
    mu, scale = np.log1p(np.array([0.05, 0.5, 1.0, 2.0, 2.9, 0.3])), np.array([0.02, 0.05, 0.1, 0.3, 0.2, 0.4])
    xi = _latent_points(n, seed=1)
    cop = _pca_basis(_latent_points(200)) | dict(rho=0.3, clustering=SPATIAL)
    ra, dec = _sky(n)
    draws = _sample(cop, xi, mu, scale, NU, 3000, np.random.default_rng(1), ra=ra, dec=dec)
    assert np.all((draws >= 0) & (draws <= DEFAULT_ZMAX))
    for i in range(n):
        assert stats.kstest(pz_cdf(draws[:, i].astype(np.float64), mu[i], scale[i], NU), "uniform").pvalue > 1e-3


def test_close_objects_are_correlated_and_far_ones_not():
    """g of two objects 10" apart at the same z_F has correlation ~ rho; 1 degree apart, ~ 0 (latent rho = 0)."""
    from znn.copula import _pit_scores

    xi = np.zeros((3, 16))
    cop = _pca_basis(_latent_points(200)) | dict(rho=0.0, clustering=SPATIAL)
    ra, dec = np.array([10.0, 10.0, 11.0]), np.array([-30.0, -30 + 10 / 3600, -29.0])
    mu, scale = np.full(3, np.log1p(0.7)), np.full(3, 0.05)
    draws = _sample(cop, xi, mu, scale, NU, 6000, np.random.default_rng(2), ra=ra, dec=dec)
    g = np.stack([_pit_scores(draws[:, i].astype(np.float64), mu[i], scale[i], NU) for i in range(3)])
    c = np.corrcoef(g)
    expected = cl.spatial_kernel(10.0, 0.0, SPATIAL["rho"], SPATIAL["sigma_theta"], SPATIAL["sigma_dz"])
    assert c[0, 1] == pytest.approx(expected, abs=0.05) and abs(c[0, 2]) < 0.05


def test_draws_do_not_depend_on_chunk_with_clustering():
    n = 50
    xi, (ra, dec) = _latent_points(n, seed=3), _sky(n, seed=3)
    mu, scale = np.log1p(np.linspace(0.1, 2, n)), np.full(n, 0.05)
    cop = _pca_basis(_latent_points(200)) | dict(rho=0.2, clustering=SPATIAL)
    a = _sample(cop, xi, mu, scale, NU, 5, np.random.default_rng(4), ra=ra, dec=dec)
    b = _sample(cop, xi, mu, scale, NU, 5, np.random.default_rng(4), chunk=7, ra=ra, dec=dec)
    np.testing.assert_array_equal(a, b)


def test_sampling_needs_positions():
    cop = _pca_basis(_latent_points(200)) | dict(rho=0.2, clustering=SPATIAL)
    with pytest.raises(ValueError, match="positions"):
        _sample(cop, _latent_points(5), np.full(5, 0.5), np.full(5, 0.05), NU, 2, np.random.default_rng(0))
    # without the spatial term: the same draws as a copula without one
    plain = _pca_basis(_latent_points(200)) | dict(rho=0.2)
    a = _sample(cop, _latent_points(5), np.full(5, 0.5), np.full(5, 0.05), NU, 2, np.random.default_rng(0),
                clustering=False)
    b = _sample(plain, _latent_points(5), np.full(5, 0.5), np.full(5, 0.05), NU, 2, np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)


def _clustered_scores(n, spatial, seed, size_deg=1.0):
    """Normal scores with exactly the spatial correlation (one realisation of the field plus independent noise)."""
    rng = np.random.default_rng(seed)
    ra, dec = _sky(n, size_deg, seed)
    mu = np.log1p(rng.uniform(0.2, 1.2, n))
    f = cl.spatial_field(spatial, cl.unit_vectors(ra, dec), mu, cl.draw_features(spatial, 1, rng))[:, 0]
    return ra, dec, mu, f + np.sqrt(1 - spatial["rho"]) * rng.standard_normal(n)


def test_pair_correlations_follow_the_kernel():
    """The measured correlation in the same slice falls with theta like the kernel (up to the integral constraint)."""
    one = dict(rho=0.3, sigma_theta=120.0, sigma_dz=0.05, n_features=512)
    ra, dec, mu, u = _clustered_scores(40_000, one, seed=5)
    m = cl.measure_pair_correlations(ra, dec, mu, u, slice_width=0.01, max_offset=2, nbins=8, min_sep=10,
                                     max_sep=2400)
    model = cl.spatial_kernel(m["theta"], 0.0, one["rho"], one["sigma_theta"], one["sigma_dz"])
    xi0 = m["xi"][0] - m["xi"][0][-1]  # relative to the largest separations, where the kernel is ~0
    np.testing.assert_allclose(xi0[:4], model[:4] - model[-1], atol=0.05)


def test_fit_recovers_the_kernel():
    ra, dec, mu, u = _clustered_scores(60_000, SPATIAL, seed=6)
    fit = cl.fit_clustering(ra, dec, mu, u, slice_width=0.01, max_offset=12, nbins=10, min_sep=5, max_sep=3000)
    assert fit["sigma_theta"] == pytest.approx(60, rel=0.5)
    assert fit["sigma_dz"] == pytest.approx(0.03, rel=0.5)
    assert fit["rho"] == pytest.approx(SPATIAL["rho"], abs=0.06)
    assert fit["n_features"] == 256 and fit["measurement"]["xi"].shape == (13, 10)


def test_fit_caps_rho():
    ra, dec, mu, u = _clustered_scores(20_000, SPATIAL, seed=7)
    fit = cl.fit_clustering(ra, dec, mu, u, slice_width=0.01, max_offset=6, nbins=8, min_sep=5, max_sep=3000,
                            rho_max=0.1)
    assert fit["rho"] == pytest.approx(0.1)


def test_fit_copula_with_clustering_on_arrays():
    n = 20_000
    ra, dec, mu, u = _clustered_scores(n, SPATIAL, seed=8)
    scale = np.full(n, 0.03)
    from znn.qp_output import pz_ppf

    z_ref = pz_ppf(stats.norm.cdf(u), mu, scale, NU)
    xi = _latent_points(n, seed=8)
    cop = _fit_copula(xi, mu, scale, NU, z_ref, ra=ra, dec=dec, clustering=True,
                      clustering_kwargs=dict(slice_width=0.01, max_offset=6, nbins=8, min_sep=5, max_sep=3000))
    assert cop["clustering"] is not None and cop["rho"] + cop["clustering"]["rho"] <= 0.99 + 1e-12
    assert cop["clustering"]["rho"] == pytest.approx(0.25, abs=0.1)
    with pytest.raises(ValueError, match="positions"):
        _fit_copula(xi, mu, scale, NU, z_ref, clustering=True)
    assert _fit_copula(xi, mu, scale, NU, z_ref)["clustering"] is None


def test_fit_and_sample_on_a_catalogue_with_clustering(catalog, bands, feature_config):
    from tensorflow.keras import models
    import tensorflow as tf
    from znn.models import ToRedshift, build_model

    tf.keras.utils.set_random_seed(0)
    base = build_model(input_shape=(feature_config["n_bins"], 3))
    model = (models.Model(base.inputs[0], ToRedshift(0.5, 0.3)(base.outputs[0])),
             build_model(input_shape=(feature_config["n_bins"], 3)), NU)
    df = catalog.copy()
    df["ra"], df["dec"] = _sky(len(df), size_deg=0.05)
    kw = dict(slice_width=0.1, max_offset=2, nbins=4, min_sep=5, max_sep=200, min_slice=2)
    cop = fit_copula(model, df, bands, "i", feature_config, outlier=np.inf, clustering=True, clustering_kwargs=kw)
    assert np.ndim(cop["clustering"]["rho"]) == 0
    draws = sample_redshifts(model, cop, df, bands, "i", feature_config, n_draws=4, rng=0)
    again = sample_redshifts(model, cop, df, bands, "i", feature_config, n_draws=4, rng=0, chunk=3)
    np.testing.assert_array_equal(draws, again)
    assert np.all((draws >= 0) & (draws <= DEFAULT_ZMAX))
