import numpy as np
import pytest
import tensorflow as tf
from scipy import stats
from tensorflow.keras import layers, models

import znn
from znn.data import DEFAULT_FEATURE_CONFIG, N_CHANNELS, catalog_to_XY
from znn.models import (
    ToRedshift,
    _cross_fit_halves,
    XI_MAX,
    XI_MIN,
    _raw_nu,
    _out_of_fold_location,
    _out_of_fold_scale,
    _scale_nu,
    _student_t_nll,
    _two_outputs,
    build_model,
    load_model_file,
    predict,
    save_model_file,
)

qp = pytest.importorskip("qp")


def _make_model(n_bins, mean=0.5, std=0.3, seed=0):
    """An untrained (F, G) with the layout train_model returns: F ends in ToRedshift, G has two outputs."""
    tf.keras.utils.set_random_seed(seed)
    base = build_model(input_shape=(n_bins, 3))
    F = models.Model(base.inputs[0], ToRedshift(mean, std)(base.outputs[0]))
    G = _two_outputs(build_model(input_shape=(n_bins, 3)))
    return F, G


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


def _outputs(variance, nu):
    """G's outputs (log variance, raw nu) for a variance and degrees of freedom."""
    return np.stack([np.log(variance), _raw_nu(nu)], axis=-1).astype(np.float32)


def test_student_t_nll_is_scipy_logpdf():
    """nu is fitted, so the normalisation counts: per object, the loss is scipy's NLL of the Student-t whose variance
    is G's first output, s^2 = V (nu - 2) / nu."""
    rng = np.random.default_rng(0)
    r, V, nu = rng.normal(0, 1, 50), rng.uniform(0.1, 2.0, 50), rng.uniform(2.5, 30.0, 50)
    ours = [_student_t_nll(tf.constant([ri], tf.float32), tf.constant(_outputs(Vi, nui)[None])).numpy()
            for ri, Vi, nui in zip(r, V, nu)]
    np.testing.assert_allclose(ours, -stats.t.logpdf(r, nu, scale=np.sqrt(V * (nu - 2) / nu)), rtol=1e-4)


def test_nu_is_parametrised_by_its_inverse_between_its_bounds():
    """1/nu = XI_MIN + (XI_MAX - XI_MIN) sigmoid(raw): nu runs from NU_MIN to NU_MAX, Gaussian at the far end."""
    raw = np.array([-50.0, -2.0, 0.0, 2.0, 50.0], dtype=np.float32)
    nu = znn.models._nu(tf.constant(raw)).numpy()
    np.testing.assert_allclose(nu[[0, -1]], [znn.NU_MAX, znn.NU_MIN], rtol=1e-5)
    assert np.all(np.diff(nu) < 0)  # a larger raw output: heavier tails
    np.testing.assert_allclose(_raw_nu(nu[1:-1]), raw[1:-1], atol=1e-4)
    _, nu_back = _scale_nu(np.stack([np.zeros(3), raw[1:-1]], axis=-1))
    np.testing.assert_allclose(nu_back, nu[1:-1], rtol=1e-5)


def test_student_t_nll_minimised_at_true_variance_and_nu():
    """Over many residuals of a Student-t with variance V and nu degrees of freedom, the mean NLL is lowest there."""
    V, nu = 0.09, 4.0
    r = tf.constant(np.sqrt(V * (nu - 2) / nu) * stats.t.rvs(nu, size=400_000, random_state=1), tf.float32)

    def loss(V_, nu_):
        return _student_t_nll(r, tf.constant(np.repeat(_outputs(V_, nu_)[None], r.shape[0], axis=0))).numpy()

    Vs, nus = np.linspace(0.07, 0.11, 21), np.linspace(3.0, 6.0, 31)
    assert Vs[np.argmin([loss(v, nu) for v in Vs])] == pytest.approx(V, rel=0.05)
    assert nus[np.argmin([loss(V, n) for n in nus])] == pytest.approx(nu, abs=0.3)


def test_scale_nu_keeps_the_variance():
    variance, nu = np.array([0.01, 0.04, 0.2]), np.array([2.2, 5.0, 40.0])
    scale, nu_back = _scale_nu(_outputs(variance, nu))
    np.testing.assert_allclose(nu_back, nu, rtol=1e-5)
    np.testing.assert_allclose(scale**2 * nu / (nu - 2), variance, rtol=1e-4)


# --- training ----------------------------------------------------------------------------------------------------


def test_train_model_cross_fits_F_and_G(tmp_path, catalog, bands, feature_config):
    """
    F_A and F_B each train on half of the catalogue, with the other half as validation set (their early stopping), and
    so do G_A and G_B; F is the average of F_A and F_B, G of G_A and G_B. Both read the brightness channel.
    """
    feature_config = znn.with_brightness(catalog, bands, "i", feature_config)
    tf.keras.utils.set_random_seed(0)
    model, ((h_a, h_b), (h_ga, h_gb)) = znn.train_model(
        build_model, catalog, bands, "i", feature_config, EPOCHS=2, BATCH_SIZE=8, pretraining=None
    )
    F, G = model
    assert F.inputs[0].shape[-1] == G.inputs[0].shape[-1] == N_CHANNELS + 1
    n = len(catalog)
    for h, n_fit in ((h_a, n // 2), (h_b, n - n // 2), (h_ga, n // 2), (h_gb, n - n // 2)):
        assert "loss" in h.history and "val_loss" in h.history
        assert h.params["steps"] == int(np.ceil(n_fit / 8))  # in batches of 8

    X, _ = catalog_to_XY(catalog, bands, "i", feature_config)
    X_G = X
    F_a, F_b = (layer for layer in F.layers if isinstance(layer, models.Model))
    assert isinstance(F_a.layers[-1], ToRedshift) and isinstance(F_b.layers[-1], ToRedshift)
    halves = 0.5 * (F_a.predict(X, verbose=0) + F_b.predict(X, verbose=0))
    np.testing.assert_allclose(F.predict(X, verbose=0), halves, rtol=1e-5)
    G_a, G_b = (layer for layer in G.layers if isinstance(layer, models.Model))
    assert (G_a.name, G_b.name) == ("G_A", "G_B")
    assert G.output_shape == (None, 2)
    np.testing.assert_allclose(G.predict(X_G, verbose=0),
                               0.5 * (G_a.predict(X_G, verbose=0) + G_b.predict(X_G, verbose=0)), rtol=1e-5)
    assert np.all(np.isfinite(G.predict(X_G, verbose=0)))
    # the copula's latents: F_A's, F_B's, G_A's and G_B's, concatenated
    np.testing.assert_allclose(znn.latent(model, X)[:, :64], znn.models._head_input(F_a, X), rtol=1e-6)
    np.testing.assert_allclose(znn.latent(model, X)[:, 3 * 64:], znn.models._head_input(G_b, X_G), rtol=1e-6)
    assert znn.latent(model, X).shape == (n, 4 * 64)
    save_model_file(tmp_path / "model.pkl", model, bands, "i", feature_config)
    loaded, _ = load_model_file(tmp_path / "model.pkl")
    np.testing.assert_allclose(loaded[0].predict(X, verbose=0), F.predict(X, verbose=0), rtol=1e-6)
    # out of fold, also from the saved model: F_B's prediction on half A, F_A's on half B
    A, B = _cross_fit_halves(n)
    expected = np.empty(n)
    expected[A] = np.log1p(F_b.predict(X[A], verbose=0).ravel())
    expected[B] = np.log1p(F_a.predict(X[B], verbose=0).ravel())
    outputs = np.empty((n, 2))
    outputs[A] = G_b.predict(X_G[A], verbose=0)
    outputs[B] = G_a.predict(X_G[B], verbose=0)
    np.testing.assert_allclose(loaded[1].predict(X_G, verbose=0), G.predict(X_G, verbose=0), rtol=1e-6)
    for mod in (model, loaded):
        np.testing.assert_allclose(_out_of_fold_location(mod, X), expected, rtol=1e-5)
        for got, want in zip(_out_of_fold_scale(mod, X), _scale_nu(outputs)):
            np.testing.assert_allclose(got, want, rtol=1e-5)

    # G alone around the cross-fitted F
    G_alone, _ = znn.models._train_variance_model(build_model, X, catalog["redshift"].to_numpy(), loaded[0], EPOCHS=1,
                                                  BATCH_SIZE=8)
    assert np.all(np.isfinite(G_alone.predict(X_G, verbose=0)))

    # a trained model as pretraining: F_A and F_B start from its F_A
    tf.keras.utils.set_random_seed(1)
    znn.train_model(build_model, catalog, bands, "i", feature_config, EPOCHS=1, BATCH_SIZE=8, pretraining=model)


def test_pretrained_brightness_is_read_next_to_the_keras_file(tmp_path):
    import json

    assert znn.pretrained_brightness("popcosmos") is None  # shipped without brightness
    assert znn.pretrained_brightness(None) is None
    scaling = {"m0": 23.5, "m_scale": 1.5, "m_fill": 25.5}
    (tmp_path / "pre.json").write_text(json.dumps({"brightness": scaling}))
    assert znn.pretrained_brightness(str(tmp_path / "pre.keras")) == scaling


def test_widened_pretraining_computes_what_it_did():
    """F started from a pre-training on fewer channels than X has: zero weights on the extra ones."""
    start = znn.load_pretrained()
    n_bins = start.inputs[0].shape[1]
    X = np.random.default_rng(0).normal(size=(16, n_bins, N_CHANNELS + 1)).astype("float32")
    body = znn.models._widen(start, build_model, X.shape[1:])
    before = models.Model(start.inputs[0], start.layers[-1].input).predict(X[..., :N_CHANNELS], verbose=0)
    np.testing.assert_array_equal(body.predict(X, verbose=0), before)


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


def test_train_variance_model_stops_on_the_validation_loss_and_keeps_its_best_epoch(feature_config):
    """With a validation set, G is the network of the epoch of lowest validation loss, not of the last epoch."""
    from znn.models import train_variance_model

    rng = np.random.default_rng(6)
    n, n_bins = 64, feature_config["n_bins"]
    X = rng.normal(size=(n, n_bins, 4)).astype(np.float32)
    R = 0.05 * rng.standard_t(5.0, n)  # residuals unrelated to X: G can only memorize them, the validation loss rises
    X_val, R_val = rng.normal(size=(32, n_bins, 4)).astype(np.float32), 0.05 * rng.standard_t(5.0, 32)
    tf.keras.utils.set_random_seed(0)
    G, h = train_variance_model(build_model, X, R, EPOCHS=12, BATCH_SIZE=16, validation=(X_val, R_val))
    assert G.output_shape == (None, 2)
    val = np.asarray(h.history["val_loss"])
    rms2 = np.mean(R**2)  # G trains on the residuals standardised by their root mean square
    outputs = G.predict(X_val, verbose=0) - np.array([np.log(rms2), 0.0])
    best = _student_t_nll(tf.constant(R_val / np.sqrt(rms2), tf.float32), tf.constant(outputs, tf.float32)).numpy()
    assert best == pytest.approx(val.min(), rel=1e-3)  # the restored weights: those of the lowest validation loss


# --- save / load -------------------------------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path, catalog, bands, feature_config):
    model = _make_model(feature_config["n_bins"])
    path = tmp_path / "model.pkl"
    save_model_file(path, model, bands, "i", feature_config)
    loaded, features = load_model_file(path)

    assert set(features) == {"bands", "ref_band", "config", "filter_curves"}
    assert features["ref_band"] == "i" and features["config"] == feature_config
    assert list(features["filter_curves"]) == list(bands)

    X, _ = catalog_to_XY(catalog, bands, "i", feature_config)
    assert len(loaded) == 2
    for orig, back in zip(model, loaded):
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


def _constant_net(shape, z, name, n_outputs=1):
    """A network predicting z for every object (then 0 for its other outputs)."""
    inputs = layers.Input(shape)
    bias = tf.keras.initializers.Constant([z] + [0.0] * (n_outputs - 1))
    out = layers.Dense(n_outputs, kernel_initializer="zeros", bias_initializer=bias)(layers.Flatten()(inputs))
    return models.Model(inputs, out, name=name)


def test_out_of_fold_location_takes_each_object_from_the_half_that_did_not_see_it():
    n, shape = 101, (8, 3)
    F_A, F_B = _constant_net(shape, 0.2, "F_A"), _constant_net(shape, 0.7, "F_B")
    inputs = layers.Input(shape)
    F = models.Model(inputs, layers.Average()([F_A(inputs), F_B(inputs)]))
    X = np.random.default_rng(0).normal(size=(n, *shape)).astype(np.float32)
    mu = _out_of_fold_location((F, None, None), X)
    A, B = _cross_fit_halves(n)
    assert len(A) + len(B) == n and not np.intersect1d(A, B).size
    np.testing.assert_allclose(mu[A], np.log1p(0.7), rtol=1e-6)  # F_B's: F_B was trained on B
    np.testing.assert_allclose(mu[B], np.log1p(0.2), rtol=1e-6)  # F_A's


def test_out_of_fold_scale_takes_each_object_from_the_half_that_did_not_see_it():
    n, shape = 101, (8, 3)
    G_A, G_B = _constant_net(shape, np.log(0.1**2), "G_A", 2), _constant_net(shape, np.log(0.3**2), "G_B", 2)
    inputs = layers.Input(shape)
    G = models.Model(inputs, layers.Average()([G_B(inputs), G_A(inputs)]))  # found by name, not by order
    X = np.random.default_rng(0).normal(size=(n, *shape)).astype(np.float32)
    scale, nu = _out_of_fold_scale((None, G), X)
    A, B = _cross_fit_halves(n)
    np.testing.assert_allclose(nu, 2.0 / (XI_MIN + XI_MAX), rtol=1e-5)  # a raw nu of 0: 1/nu halfway
    core = np.sqrt((nu[0] - 2.0) / nu[0])  # a variance V splits into a core scale s^2 = V (nu - 2) / nu
    np.testing.assert_allclose(scale[A], 0.3 * core, rtol=1e-5)  # G_B's: G_B was trained on B
    np.testing.assert_allclose(scale[B], 0.1 * core, rtol=1e-5)  # G_A's
