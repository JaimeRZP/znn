"""G learning the Student-t degrees of freedom per object (train_model with nu=None)."""

import numpy as np
import pytest
import tensorflow as tf
from scipy import stats

import znn
from znn.copula import fit_copula, sample_redshifts
from znn.models import NU_MAX, TAU_MAX, _location_scale, _student_t_nll_learned_nu, build_model
from znn.qp_output import pz_cdf, pz_ppf

qp = pytest.importorskip("qp")


def test_loss_is_scipy_logpdf_up_to_a_constant():
    rng = np.random.default_rng(0)
    y, log_s2, nu = rng.normal(size=50), rng.normal(-2, 1, 50), rng.uniform(2.1, 10, 50)
    loss = _student_t_nll_learned_nu(tf.constant(y), tf.constant(np.c_[log_s2, 1 / nu]))
    nll = -stats.t.logpdf(y, nu, scale=np.exp(0.5 * log_s2)) - 0.5 * np.log(np.pi)
    np.testing.assert_allclose(float(loss), nll.mean(), rtol=1e-8)


def test_pz_functions_take_nu_per_object():
    mu, scale, nu = np.array([0.3, 0.9, 1.4]), np.array([0.05, 0.1, 0.2]), np.array([2.5, 5.0, 10.0])
    q = np.array([0.1, 0.5, 0.9])
    z = pz_ppf(q, mu, scale, nu)
    np.testing.assert_allclose(z, [pz_ppf(q[k], mu[k], scale[k], nu[k]) for k in range(3)])
    np.testing.assert_allclose(pz_cdf(z, mu, scale, nu), q, rtol=1e-8)


def test_train_save_predict_and_sample_with_learned_nu(tmp_path, catalog, bands, feature_config):
    tf.keras.utils.set_random_seed(0)
    model, _ = znn.train_model(
        build_model, catalog, bands, "i", feature_config, nu=None, EPOCHS=2, BATCH_SIZE=8, pretraining=None
    )
    X, _ = znn.catalog_to_XY(catalog, bands, "i", feature_config)
    _, _, nu = _location_scale(model, X)
    assert model[2] is None and nu.shape == (len(catalog),)
    assert np.all((nu > 1 / TAU_MAX - 1e-4) & (nu < NU_MAX + 1e-4))

    znn.save_model_file(tmp_path / "model.pkl", model, bands, "i", feature_config)
    loaded, features = znn.load_model_file(tmp_path / "model.pkl")
    for a, b in zip(_location_scale(loaded, X), _location_scale(model, X)):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    pz = znn.predict(loaded, catalog, **features)
    assert pz.npdf == len(catalog) and np.all(np.isfinite(pz.ancil["zmean"]))
    draws = sample_redshifts(loaded, fit_copula(loaded, catalog, **features), catalog, n_draws=3, rng=0, **features)
    assert draws.shape == (3, len(catalog)) and np.all(np.isfinite(draws))
