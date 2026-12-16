import numpy as np
import pytest
import tensorflow as tf
from scipy import stats
from tensorflow.keras import layers, models

import znn
from znn.data import DEFAULT_FEATURE_CONFIG, catalog_to_XY
from znn.models import (
    ToRedshift,
    _cross_fit_halves,
    _out_of_fold_location,
    _out_of_fold_scale,
    _student_t_nll,
    build_model,
    load_model_file,
    predict,
    save_model_file,
)

qp = pytest.importorskip("qp")


def _make_model(n_bins, mean=0.5, std=0.3, nu=5.0, seed=0):
    """An untrained (F, G, nu) with the layout train_model returns: F ends in ToRedshift."""
    tf.keras.utils.set_random_seed(seed)
    base = build_model(input_shape=(n_bins, 3))
    F = models.Model(base.inputs[0], ToRedshift(mean, std)(base.outputs[0]))
    G = build_model(input_shape=(n_bins, 3))
    return F, G, nu


# --- network dimensions ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_bins", [8, 32])
def test_build_model_dimensions(n_bins):
    """(n_bins, 3) features in, one number out; 3 stages of 32/64/128 channels, halving the length after two."""
    model = build_model(input_shape=(n_bins, 3))
    assert model.input_shape == (None, n_bins, 3)
    assert model.output_shape == (None, 1)

    pools = [layer for layer in model.layers if isinstance(layer, layers.MaxPooling1D)]
    assert [tuple(p.output.shape[1:]) for p in pools] == [(n_bins // 2, 32), (n_bins // 4, 64)]
    adds = [layer for layer in model.layers if isinstance(layer, layers.Add)]
    assert [a.output.shape[-1] for a in adds] == [32, 32, 64, 64, 128, 128]  # 2 residual blocks per stage
    assert isinstance(model.layers[-1], layers.Dense) and model.layers[-1].units == 1

    x = np.zeros((5, n_bins, 3), dtype=np.float32)
    assert model.predict(x, verbose=0).shape == (5, 1)


def test_parameter_count_independent_of_n_bins():
    """Global pooling before the head: the weights do not depend on the number of wavelength bins."""
    assert build_model((8, 3)).count_params() == build_model((32, 3)).count_params() == 273105


def test_pretrained_matches_default_feature_config():
    F = znn.load_pretrained()
    assert F.input_shape == (None, DEFAULT_FEATURE_CONFIG["n_bins"], 3)
    assert F.output_shape == (None, 1)
    assert isinstance(F.layers[-1], ToRedshift)
    assert F.count_params() == build_model((DEFAULT_FEATURE_CONFIG["n_bins"], 3)).count_params()


# --- building blocks ---------------------------------------------------------------------------------------------


def test_to_redshift():
    layer = ToRedshift(0.5, 0.2)
    y = np.array([[-1.0], [0.0], [2.0]], dtype=np.float32)
    np.testing.assert_allclose(layer(y).numpy(), np.expm1(y * 0.2 + 0.5), rtol=1e-6)
    clone = ToRedshift.from_config(layer.get_config())
    assert (clone.mean, clone.std) == (0.5, 0.2)


def test_student_t_nll_is_scipy_logpdf_up_to_constant():
    nu = 5.0
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 50).astype(np.float32)
    s = rng.uniform(0.1, 2.0, 50).astype(np.float32)
    loss = _student_t_nll(nu)
    ours = np.array([loss(tf.constant([ri]), tf.constant([np.log(si**2)])).numpy() for ri, si in zip(r, s)])
    scipy_nll = -stats.t.logpdf(r, nu, scale=s)
    offset = scipy_nll - ours
    np.testing.assert_allclose(offset, offset[0], atol=1e-5)  # differ only by the normalising constant
    expected = -stats.t.logpdf(0.0, nu)  # the constant: the NLL of a zero residual at unit scale
    assert offset[0] == pytest.approx(expected, abs=1e-5)


def test_student_t_nll_minimised_at_true_scale():
    """Over many residuals drawn with scale s, the mean NLL is lowest when G predicts log s^2."""
    nu, s = 5.0, 0.3
    r = tf.constant(stats.t.rvs(nu, scale=s, size=200_000, random_state=1).astype(np.float32))
    loss = _student_t_nll(nu)
    grid = np.linspace(0.2, 0.4, 41)
    values = [loss(r, tf.fill(r.shape, float(np.log(g**2)))).numpy() for g in grid]
    assert grid[np.argmin(values)] == pytest.approx(s, abs=0.01)


# --- training ----------------------------------------------------------------------------------------------------


def test_train_model_cross_fits_F_and_G(tmp_path, catalog, bands, feature_config):
    """
    F_A and F_B each train on half of the catalogue, with the other half as validation set (their early stopping), and
    so do G_A and G_B; F is the average of F_A and F_B, G of G_A and G_B.
    """
    tf.keras.utils.set_random_seed(0)
    model, ((h_a, h_b), (h_ga, h_gb)) = znn.train_model(
        build_model, catalog, bands, "i", feature_config, EPOCHS=2, BATCH_SIZE=8, pretraining=None
    )
    F, G, nu = model
    assert nu == znn.DEFAULT_NU
    n = len(catalog)
    for h, n_fit in ((h_a, n // 2), (h_b, n - n // 2), (h_ga, n // 2), (h_gb, n - n // 2)):
        assert "loss" in h.history and "val_loss" in h.history
        assert h.params["steps"] == int(np.ceil(n_fit / 8))  # in batches of 8

    X, _ = catalog_to_XY(catalog, bands, "i", feature_config)
    F_a, F_b = (layer for layer in F.layers if isinstance(layer, models.Model))
    assert isinstance(F_a.layers[-1], ToRedshift) and isinstance(F_b.layers[-1], ToRedshift)
    halves = 0.5 * (F_a.predict(X, verbose=0) + F_b.predict(X, verbose=0))
    np.testing.assert_allclose(F.predict(X, verbose=0), halves, rtol=1e-5)
    G_a, G_b = (layer for layer in G.layers if isinstance(layer, models.Model))
    assert (G_a.name, G_b.name) == ("G_A", "G_B")
    np.testing.assert_allclose(G.predict(X, verbose=0),
                               0.5 * (G_a.predict(X, verbose=0) + G_b.predict(X, verbose=0)), rtol=1e-5)
    assert np.all(np.isfinite(G.predict(X, verbose=0)))
    # the copula's latents: F_A's, F_B's, G_A's and G_B's, concatenated
    np.testing.assert_allclose(znn.latent(model, X)[:, :64], znn.models._head_input(F_a, X), rtol=1e-6)
    np.testing.assert_allclose(znn.latent(model, X)[:, 3 * 64:], znn.models._head_input(G_b, X), rtol=1e-6)
    assert znn.latent(model, X).shape == (n, 4 * 64)
    save_model_file(tmp_path / "model.pkl", model, bands, "i", feature_config)
    loaded, _ = load_model_file(tmp_path / "model.pkl")
    np.testing.assert_allclose(loaded[0].predict(X, verbose=0), F.predict(X, verbose=0), rtol=1e-6)
    # out of fold, also from the saved model: F_B's prediction on half A, F_A's on half B
    A, B = _cross_fit_halves(n)
    expected = np.empty(n)
    expected[A] = np.log1p(F_b.predict(X[A], verbose=0).ravel())
    expected[B] = np.log1p(F_a.predict(X[B], verbose=0).ravel())
    expected_scale = np.empty(n)
    expected_scale[A] = np.exp(0.5 * G_b.predict(X[A], verbose=0).ravel())
    expected_scale[B] = np.exp(0.5 * G_a.predict(X[B], verbose=0).ravel())
    np.testing.assert_allclose(loaded[1].predict(X, verbose=0), G.predict(X, verbose=0), rtol=1e-6)
    for m in (model, loaded):
        np.testing.assert_allclose(_out_of_fold_location(m, X), expected, rtol=1e-5)
        np.testing.assert_allclose(_out_of_fold_scale(m, X), np.maximum(expected_scale, 1e-3), rtol=1e-5)

    # a G alone around the cross-fitted F (as when retraining G for another nu), from F's residuals
    G_alone, _ = znn.models.train_scale_model(build_model, X, catalog["redshift"].to_numpy(), loaded[0], EPOCHS=1,
                                              BATCH_SIZE=8)
    assert np.all(np.isfinite(G_alone.predict(X, verbose=0)))

    # a trained model as pretraining: F_A and F_B start from its F_A
    tf.keras.utils.set_random_seed(1)
    znn.train_model(build_model, catalog, bands, "i", feature_config, EPOCHS=1, BATCH_SIZE=8, pretraining=model)


def test_train_mean_model_stops_on_the_validation_loss_and_keeps_its_best_epoch(feature_config):
    """With a validation set, F is the network of the epoch of lowest validation loss, not of the last epoch."""
    from znn.models import train_mean_model

    rng = np.random.default_rng(5)
    n, n_bins = 64, feature_config["n_bins"]
    X = rng.normal(size=(n, n_bins, 3)).astype(np.float32)
    Y = rng.uniform(0.1, 1.5, n)  # labels unrelated to X: F can only memorize them, and the validation loss rises
    X_val, Y_val = rng.normal(size=(32, n_bins, 3)).astype(np.float32), rng.uniform(0.1, 1.5, 32)
    tf.keras.utils.set_random_seed(0)
    F, h = train_mean_model(build_model, X, Y, EPOCHS=12, BATCH_SIZE=16, pretraining=None, validation=(X_val, Y_val))
    val = np.asarray(h.history["val_loss"])
    to_z = F.layers[-1]
    pred = models.Model(F.inputs[0], to_z.input).predict(X_val, verbose=0).ravel()
    best = np.mean((pred - (np.log1p(Y_val) - to_z.mean) / to_z.std) ** 2)
    assert best == pytest.approx(val.min(), rel=1e-3)  # the restored weights: those of the lowest validation loss


def test_train_scale_model_stops_on_the_validation_loss_and_keeps_its_best_epoch(feature_config):
    """With a validation set, G is the network of the epoch of lowest validation loss, not of the last epoch."""
    from znn.models import train_scale_model

    rng = np.random.default_rng(6)
    n, n_bins, nu = 64, feature_config["n_bins"], 5.0
    F = _make_model(n_bins)[0]
    X = rng.normal(size=(n, n_bins, 3)).astype(np.float32)
    std = F.layers[-1].std
    R = std * rng.standard_t(nu, n)  # residuals unrelated to X: G can only memorize them, and the validation loss rises
    X_val, R_val = rng.normal(size=(32, n_bins, 3)).astype(np.float32), std * rng.standard_t(nu, 32)
    tf.keras.utils.set_random_seed(0)
    G, h = train_scale_model(build_model, X, None, F, nu, EPOCHS=12, BATCH_SIZE=16, R=R, validation=(X_val, R_val))
    val = np.asarray(h.history["val_loss"])
    log_scale2 = G.predict(X_val, verbose=0).ravel() - np.log(std**2)  # in F's standardised units, as G trains
    best = _student_t_nll(nu)(tf.constant(R_val / std, tf.float32), tf.constant(log_scale2, tf.float32)).numpy()
    assert best == pytest.approx(val.min(), rel=1e-3)  # the restored weights: those of the lowest validation loss


# --- save / load -------------------------------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path, catalog, bands, feature_config):
    model = _make_model(feature_config["n_bins"])
    path = tmp_path / "model.pkl"
    save_model_file(path, model, bands, "i", feature_config)
    loaded, features = load_model_file(path)

    assert loaded[2] == model[2]
    assert set(features) == {"bands", "ref_band", "config", "filter_curves"}
    assert features["ref_band"] == "i" and features["config"] == feature_config
    assert list(features["filter_curves"]) == list(bands)

    X, _ = catalog_to_XY(catalog, bands, "i", feature_config)
    for orig, back in zip(model[:2], loaded[:2]):
        np.testing.assert_allclose(back.predict(X, verbose=0), orig.predict(X, verbose=0), rtol=1e-6)
    assert isinstance(loaded[0].layers[-1], ToRedshift)


def test_loaded_model_predicts_without_filter_files(tmp_path, catalog, bands, feature_config):
    """The filter curves are stored in the model file: predicting must not need the original files."""
    model = _make_model(feature_config["n_bins"])
    path = tmp_path / "model.pkl"
    save_model_file(path, model, bands, "i", feature_config)
    for _, filter_file in bands.values():
        (tmp_path / filter_file).unlink()

    loaded, features = load_model_file(path)
    pz = predict(loaded, catalog, **features, ids=np.arange(len(catalog)) + 1000)
    expected = predict(model, catalog, bands, "i", feature_config, filter_curves=features["filter_curves"])

    assert isinstance(pz, qp.Ensemble) and pz.npdf == len(catalog)
    np.testing.assert_array_equal(pz.ancil["object_id"], np.arange(len(catalog)) + 1000)
    np.testing.assert_allclose(pz.ancil["zmean"], expected.ancil["zmean"], rtol=1e-5)
    np.testing.assert_allclose(pz.objdata["xvals"], expected.objdata["xvals"], rtol=1e-5)



# --- out-of-fold locations ---------------------------------------------------------------------------------------


def _constant_net(shape, z, name):
    """A network predicting the redshift z for every object."""
    inputs = layers.Input(shape)
    out = layers.Dense(1, kernel_initializer="zeros", bias_initializer=tf.keras.initializers.Constant(z))(
        layers.Flatten()(inputs))
    return models.Model(inputs, out, name=name)


def test_out_of_fold_location_takes_each_object_from_the_half_that_did_not_see_it():
    n, shape = 101, (8, 3)
    F_A, F_B = _constant_net(shape, 0.2, "F_A"), _constant_net(shape, 0.7, "F_B")
    inputs = layers.Input(shape)
    F = models.Model(inputs, layers.Average()([F_A(inputs), F_B(inputs)]))
    X = np.random.default_rng(0).normal(size=(n, *shape)).astype(np.float32)
    mu = _out_of_fold_location((F, None, 5.0), X)
    A, B = _cross_fit_halves(n)
    assert len(A) + len(B) == n and not np.intersect1d(A, B).size
    np.testing.assert_allclose(mu[A], np.log1p(0.7), rtol=1e-6)  # F_B's: F_B was trained on B
    np.testing.assert_allclose(mu[B], np.log1p(0.2), rtol=1e-6)  # F_A's


def test_out_of_fold_and_latent_refuse_a_network_that_is_not_cross_fitted():
    model = _make_model(8)
    X = np.zeros((5, 8, 3), np.float32)
    for f in (_out_of_fold_location, _out_of_fold_scale, znn.latent):
        with pytest.raises(ValueError, match="not cross-fitted"):
            f(model, X)


def test_out_of_fold_scale_takes_each_object_from_the_half_that_did_not_see_it():
    n, shape = 101, (8, 3)
    G_A, G_B = _constant_net(shape, np.log(0.1**2), "G_A"), _constant_net(shape, np.log(0.3**2), "G_B")
    inputs = layers.Input(shape)
    G = models.Model(inputs, layers.Average()([G_B(inputs), G_A(inputs)]))  # found by name, not by order
    X = np.random.default_rng(0).normal(size=(n, *shape)).astype(np.float32)
    scale = _out_of_fold_scale((None, G, 5.0), X)
    A, B = _cross_fit_halves(n)
    np.testing.assert_allclose(scale[A], 0.3, rtol=1e-5)  # G_B's: G_B was trained on B
    np.testing.assert_allclose(scale[B], 0.1, rtol=1e-5)  # G_A's
