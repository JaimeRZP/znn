import os
import pickle

import numpy as np
import tensorflow as tf
from scipy.special import expit, logit
from tensorflow.keras import callbacks, layers, models

from .data import DEFAULT_FEATURE_CONFIG, catalog_to_XY
from .io import catalog_to_mags, load_filter_curves
from .qp_output import DEFAULT_ZMAX, package_pdfs

__all__ = [
    "build_model",
    "ToRedshift",
    "train_mean_model",
    "train_variance_model",
    "with_brightness",
    "train_model",
    "predict",
    "latent",
    "save_model_file",
    "load_model_file",
    "load_pretrained",
    "PRETRAINED_DIR",
    "DEFAULT_PRETRAINING",
    "DEFAULT_NU",
    "NU_MIN",
    "NU_MAX",
]

# Pre-trained models shipped with znn, as <name>.keras: "popcosmos" is an F trained on the pop-cosmos mock, on the
# default feature grid (see README)
PRETRAINED_DIR = os.path.join(os.path.dirname(__file__), "pretrained")
DEFAULT_PRETRAINING = "popcosmos"
DEFAULT_NU = 5.0  # degrees of freedom of the Student-t G starts from, for every object
NU_MIN = 2.05  # G's degrees of freedom are above this: the Student-t's variance, which G predicts, stays finite
NU_MAX = 1000.0  # and below this, Gaussian for any practical purpose (and lgamma stays accurate in float32)
# G predicts 1/nu, the tailedness (0 for a Gaussian), in [1/NU_MAX, 1/NU_MIN]: xi = XI_MIN + (XI_MAX - XI_MIN) sigmoid(raw)
XI_MIN, XI_MAX = 1.0 / NU_MAX, 1.0 / NU_MIN


def _squeeze_excite(x, ratio=4):
    """Channel attention: reweight each channel by a gate computed from its average over wavelength."""
    channels = x.shape[-1]
    s = layers.GlobalAveragePooling1D()(x)
    s = layers.Dense(max(channels // ratio, 4), activation="relu")(s)
    s = layers.Dense(channels, activation="sigmoid")(s)
    s = layers.Reshape((1, channels))(s)
    return layers.Multiply()([x, s])


def _residual_se_block(x, width, kernel_size=3):
    """Two conv-BN layers and a squeeze-excitation gate, added to an identity skip (1x1 conv if the width changes)."""
    shortcut = x
    if x.shape[-1] != width:
        shortcut = layers.Conv1D(width, kernel_size=1, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)

    y = layers.Conv1D(width, kernel_size=kernel_size, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv1D(width, kernel_size=kernel_size, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    y = _squeeze_excite(y)

    y = layers.Add()([shortcut, y])
    return layers.Activation("relu")(y)


def build_model(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(32, kernel_size=7, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    for stage, width in enumerate([32, 64, 128]):
        x = _residual_se_block(x, width)
        x = _residual_se_block(x, width)
        if stage < 2:
            x = layers.MaxPooling1D()(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1)(x)
    return models.Model(inputs, outputs)


@tf.keras.utils.register_keras_serializable(package="znn")
class ToRedshift(layers.Layer):
    """Map a standardised log(1 + z) output back to redshift: z = exp(y * std + mean) - 1."""

    def __init__(self, mean, std, **kwargs):
        super().__init__(**kwargs)
        self.mean = float(mean)
        self.std = float(std)

    def call(self, y):
        return tf.math.expm1(y * self.std + self.mean)

    def get_config(self):
        config = super().get_config()
        config.update({"mean": self.mean, "std": self.std})
        return config


@tf.keras.utils.register_keras_serializable(package="znn")
class AddConstant(layers.Layer):
    """Add a constant vector to the last axis: G's outputs back in log(1 + z) (see train_variance_model)."""

    def __init__(self, values, **kwargs):
        super().__init__(**kwargs)
        self.values = [float(v) for v in values]

    def call(self, x):
        return x + tf.constant(self.values, dtype=x.dtype)

    def get_config(self):
        config = super().get_config()
        config.update({"values": self.values})
        return config


def _callbacks(monitor="loss"):
    """Early stopping (restoring the best weights) and learning-rate reduction, both following monitor."""
    early_stop = callbacks.EarlyStopping(monitor=monitor, patience=5, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    return [early_stop, reduce_lr]


def _first(F):
    """A single network of F: F itself, or F_A if F is the average of F_A and F_B (see _train_model)."""
    return _networks(F)[0]


def _start(pretraining):
    """The model F starts from: None (from scratch), load_pretrained(pretraining), or a trained model's F (F_A)."""
    if isinstance(pretraining, str):
        return load_pretrained(pretraining)
    start = pretraining[0] if isinstance(pretraining, tuple) else pretraining
    return None if start is None else _first(start)


def train_mean_model(build_model_func, X, Y, EPOCHS=100, BATCH_SIZE=256, pretraining=DEFAULT_PRETRAINING,
                     validation=None):
    """
    Train F, the network predicting the redshift, with MSE on log(1 + z), on all the objects given. Returns
    (F, history).

    validation: (X_val, Y_val), objects F is not trained on: early stopping and learning-rate reduction then follow
    the loss on them, and F is the network of the epoch where it was lowest (the training loss keeps falling as F
    memorizes the labels of its training objects, noisy ones included). By default they follow the training loss.

    The target is standardised with the training redshifts; a ToRedshift layer appended to the trained network maps
    its output back to z. pretraining: what F starts from: "popcosmos" (default, shipped with znn; X must be built
    with the default feature config), the path of a .keras file (see load_pretrained), a trained model (its F), or
    None (from scratch). From a pre-training, F keeps its ToRedshift normalisation; nothing is frozen.
    """
    tf.keras.backend.clear_session()

    T_train = np.log1p(Y)

    start = _start(pretraining)
    if start is None:
        model = build_model_func(input_shape=X.shape[1:])
        Y_mean, Y_std = T_train.mean(), T_train.std()
    else:
        start_model = tf.keras.models.clone_model(start)  # a copy, so start is left untouched
        start_model.set_weights(start.get_weights())
        to_z = start_model.layers[-1]
        Y_mean, Y_std = to_z.mean, to_z.std
        model = models.Model(start_model.inputs[0], to_z.input)

    if validation is not None:
        X_val, Y_val = validation
        validation = (X_val, (np.log1p(Y_val) - Y_mean) / Y_std)  # standardised as the training target

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    history = model.fit(
        X,
        (T_train - Y_mean) / Y_std,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=validation,
        callbacks=_callbacks("loss" if validation is None else "val_loss"),
        verbose=2,
    )
    return models.Model(model.inputs[0], ToRedshift(Y_mean, Y_std)(model.outputs[0])), history


def _brightness_scaling(m):
    """
    How with_brightness standardises reference-band magnitudes m: by their median and standard deviation; the
    faintest magnitude stands in for non-finite ones.
    """
    m = np.asarray(m, dtype=float)
    finite = m[np.isfinite(m)]
    return {"m0": float(np.median(finite)), "m_scale": float(np.std(finite)), "m_fill": float(finite.max())}


def with_brightness(X, m, brightness):
    """
    G's features: X with a fourth channel, the object's reference-band magnitude m standardised as brightness (see
    _brightness_scaling), constant across wavelength. F's features are X alone: the curve of X is normalised by the
    reference band, which removes the brightness from it.
    """
    m = np.asarray(m, dtype=float)
    x = (np.where(np.isfinite(m), m, brightness["m_fill"]) - brightness["m0"]) / brightness["m_scale"]
    channel = np.broadcast_to(x[:, None, None], (*X.shape[:2], 1)).astype(X.dtype)
    return np.concatenate([X, channel], axis=-1)


def _features(df, bands, ref_band, config=DEFAULT_FEATURE_CONFIG, filter_curves=None):
    """The features X of a catalogue (catalog_to_XY), its redshifts (or None) and its reference-band magnitudes."""
    X, Y = catalog_to_XY(df, bands, ref_band, config, filter_curves=filter_curves)
    m = catalog_to_mags(df, bands, config["nondetect_value"])[list(bands).index(ref_band)]
    return X, Y, np.asarray(m, dtype=float)


def _nu(raw):
    """G's degrees of freedom from its second output: 1 / (XI_MIN + (XI_MAX - XI_MIN) sigmoid(raw))."""
    return 1.0 / (XI_MIN + (XI_MAX - XI_MIN) * tf.sigmoid(raw))


def _raw_nu(nu):
    """The second output of G for degrees of freedom nu (the inverse of _nu)."""
    return logit((1.0 / np.asarray(nu, dtype=np.float64) - XI_MIN) / (XI_MAX - XI_MIN))


def _student_t_nll(y, outputs):
    """
    Keras loss of G: the Student-t negative log-likelihood of residuals y, normalisation included (nu is fitted), for
    G's outputs (log variance V, raw nu): 1/nu = XI_MIN + (XI_MAX - XI_MIN) sigmoid(raw), and the scale s of the Student-t is the one of
    variance V, s^2 = V (nu - 2) / nu.
    """
    y = tf.reshape(tf.cast(y, outputs.dtype), [-1])
    log_variance, nu = outputs[:, 0], _nu(outputs[:, 1])
    log_scale2 = log_variance + tf.math.log((nu - 2.0) / nu)
    return tf.reduce_mean(
        tf.math.lgamma(0.5 * nu) - tf.math.lgamma(0.5 * (nu + 1.0)) + 0.5 * tf.math.log(nu * np.pi)
        + 0.5 * log_scale2 + 0.5 * (nu + 1.0) * tf.math.log1p(tf.square(y) * tf.exp(-log_scale2) / nu)
    )


def _two_outputs(net):
    """net with its last Dense layer replaced by two outputs (log variance, raw nu), starting at nu = DEFAULT_NU."""
    head = next(layer for layer in reversed(net.layers) if isinstance(layer, layers.Dense))
    raw_nu = float(_raw_nu(DEFAULT_NU))
    out = layers.Dense(2, bias_initializer=tf.keras.initializers.Constant([0.0, raw_nu]))(head.input)
    return models.Model(net.inputs[0], out)


def train_variance_model(build_model_func, X, R, EPOCHS=100, BATCH_SIZE=256, validation=None):
    """
    Train G, the network predicting the spread of F's residuals R (in log(1 + z)) on features X: for each object, the
    variance V and the degrees of freedom nu of a Student-t, by its negative log-likelihood (_student_t_nll). G is
    build_model_func's network with a head of two outputs, (log V, raw nu), 1/nu = XI_MIN + (XI_MAX - XI_MIN) sigmoid(raw). Returns
    (G, history); G's first output is the log variance in log(1 + z).

    validation: (X_val, R_val), objects G is not trained on and their residuals: early stopping and learning-rate
    reduction then follow the loss on them, and G is the network of the epoch where it was lowest. By default they
    follow the training loss.

    The residuals are standardised by their root mean square; a fixed offset appended to the trained network puts
    the log variance back in log(1 + z). G starts from scratch, at nu = DEFAULT_NU for every object.
    """
    tf.keras.backend.clear_session()

    R = np.asarray(R, dtype=float)
    rms = float(np.sqrt(np.mean(R**2)))
    if validation is not None:
        X_val, R_val = validation
        validation = (X_val, np.asarray(R_val) / rms)  # standardised as the training target

    model = _two_outputs(build_model_func(input_shape=X.shape[1:]))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=_student_t_nll)
    history = model.fit(
        X,
        R / rms,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=validation,
        callbacks=_callbacks("loss" if validation is None else "val_loss"),
        verbose=2,
    )
    # a new (uncompiled) model, so its architecture (save_model_file) does not refer to the custom loss
    offset = AddConstant([np.log(rms**2), 0.0])
    return models.Model(model.inputs[0], offset(model.outputs[0])), history


def _scale_nu(outputs, min_scale=1e-3):
    """The p(z) scale (floored at min_scale) and degrees of freedom, from G's outputs (N, 2): (log variance, raw nu)."""
    outputs = np.asarray(outputs, dtype=np.float64)
    nu = 1.0 / (XI_MIN + (XI_MAX - XI_MIN) * expit(outputs[:, 1]))
    return np.maximum(np.sqrt(np.exp(outputs[:, 0]) * (nu - 2.0) / nu), min_scale), nu


def _cross_fit_halves(n):
    """The halves (A, B) of n training objects, sorted indices: F_A is trained on A, F_B on B (_train_model)."""
    perm = np.random.default_rng(0).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])


def _networks(net):
    """The networks of F or G: its two halves if it is cross-fitted (the average of the two), else [net]."""
    return [layer for layer in net.layers if isinstance(layer, models.Model)] or [net]


def _halves(net, name):
    """
    The halves (name_A, name_B) of F or G (name "F" or "G"), by their names, else in their order.
    """
    halves = _networks(net)
    by_name = {layer.name: layer for layer in halves}
    names = (name + "_A", name + "_B")
    return tuple(by_name[k] for k in names) if set(by_name) == set(names) else tuple(halves)


def _out_of_fold(halves, X):
    """The halves' outputs on each object of the training set X from the half that did not see it."""
    values = None
    for net, out in zip(halves, _cross_fit_halves(len(X))[::-1]):  # the A network on B, the B network on A
        pred = net.predict(X[out], batch_size=4096, verbose=0)
        if values is None:
            values = np.empty((len(X),) + pred.shape[1:])
        values[out] = pred
    return values


def _cross_fit(name, train_half, halves):
    """
    The two halves of F or G (name "F" or "G"), trained by cross-fitting: train_half(fit, out) trains a network on the
    objects fit, with the objects out as its validation set, and returns (network, history); name_A is trained on
    half A of halves with B as validation set, name_B the other way round.

    Returns (the average of the two, (name_A, name_B), (name_A's history, name_B's history)).
    """
    nets, histories = [], []
    for k, (fit, out) in enumerate([halves, halves[::-1]]):
        net, history = train_half(fit, out)
        # distinct names: the trainers' clear_session restarts Keras's naming
        nets.append(models.Model(net.inputs[0], net.outputs[0], name=f"{name}_{'AB'[k]}"))
        histories.append(history)
    inputs = nets[0].inputs[0]
    return models.Model(inputs, layers.Average()([net(inputs) for net in nets])), tuple(nets), tuple(histories)


def _out_of_fold_location(model, X):
    """
    F's prediction mu, in log(1 + z), of each object of the training set X (in the order train_model was given it)
    from the half of F that did not see it: F_B's on half A, F_A's on half B.
    """
    return np.log1p(_out_of_fold(_halves(model[0], "F"), X).ravel())


def _out_of_fold_scale(model, X, m, min_scale=1e-3):
    """
    G's scale (floored at min_scale) and degrees of freedom, of each object of the training set X, of reference-band
    magnitude m (in the order train_model was given it), from the half of G that did not see it: G_B's on half A, G_A's
    on half B (with _out_of_fold_location, the p(z) of the half-model (F_B, G_B) or (F_A, G_A) that did not see it).
    """
    return _scale_nu(_out_of_fold(_halves(model[1], "G"), with_brightness(X, m, model[2])), min_scale)


def _train_variance_model(build_model_func, X, Y, m, mean_model, EPOCHS=100, BATCH_SIZE=256):
    """
    The second step of _train_model, for a cross-fitted F (mean_model): G_A and G_B, on X with the brightness channel
    of the reference-band magnitudes m (with_brightness), by cross-fitting on the residuals of the half of F that did
    not see each object. Returns (G, brightness, (G_A's history, G_B's history)).
    """
    halves = _cross_fit_halves(len(Y))
    R = np.log1p(Y) - _out_of_fold_location((mean_model, None, None), X)  # each from the F that did not see it
    brightness = _brightness_scaling(m)
    X_G = with_brightness(X, m, brightness)
    variance_model, _, histories = _cross_fit(
        "G",
        lambda fit, out: train_variance_model(build_model_func, X_G[fit], R[fit], EPOCHS, BATCH_SIZE,
                                              validation=(X_G[out], R[out])),
        halves,
    )
    return variance_model, brightness, histories


def _train_model(build_model_func, X, Y, m, EPOCHS=100, BATCH_SIZE=256, pretraining=DEFAULT_PRETRAINING):
    """
    Train the model on features X, reference-band magnitudes m and redshifts Y, by cross-fitting, so that G learns
    the errors of F on objects F has not seen: the objects are split into two random halves A and B, F_A is trained
    on A and F_B on B (train_mean_model, from pretraining), then G_A on A and G_B on B (train_variance_model, from
    scratch, on X with the brightness channel, with_brightness), with the residuals of the F that did not see them:
    G_A learns F_B's residuals on A, G_B F_A's on B. F is the average of F_A and F_B, G of G_A and G_B (of their
    outputs, the log variance and raw degrees of freedom). Each half is the validation set of the other: F_A stops
    early where its loss on B is lowest, and F_B on A; G_A stops where its loss on F_A's residuals on B is lowest,
    and G_B on F_B's on A.

    Returns ((F, G, brightness), ((F_A's history, F_B's history), (G_A's history, G_B's history))).
    """
    halves = _cross_fit_halves(len(Y))
    mean_model, _, mean_histories = _cross_fit(
        "F",
        lambda fit, out: train_mean_model(build_model_func, X[fit], Y[fit], EPOCHS, BATCH_SIZE, pretraining,
                                          validation=(X[out], Y[out])),
        halves,
    )
    variance_model, brightness, variance_histories = _train_variance_model(build_model_func, X, Y, m, mean_model,
                                                                           EPOCHS, BATCH_SIZE)
    return (mean_model, variance_model, brightness), (mean_histories, variance_histories)


def train_model(
    build_model_func,
    df,
    bands,
    ref_band,
    config=DEFAULT_FEATURE_CONFIG,
    filter_curves=None,
    Y=None,
    EPOCHS=100,
    BATCH_SIZE=256,
    pretraining=DEFAULT_PRETRAINING,
):
    """
    Train the model on a catalogue: its features (catalog_to_XY, on the photometry as given; the photometric errors
    are not used), then F and G (see the top of this module), by cross-fitting on two halves of the catalogue (see
    _train_model): G learns the errors of F on objects F has not seen, as the variance and degrees of freedom of a
    Student-t per object, from X and the object's brightness. Early stopping and learning-rate reduction follow the
    loss on the other half, for each half of F and of G. The copula of the model (fit_copula) is then fitted on the
    same training set.

    df: the training catalogue (see znn.io.read_catalog).
    bands, ref_band, config, filter_curves: feature settings, as for catalog_to_XY; G also sees the magnitude in
        ref_band (with_brightness).
    Y: reference redshifts, in the order of df; by default its "redshift" column.
    pretraining: what F starts from: "popcosmos" (default, shipped with znn; needs the default feature config), the
        path of a .keras file, a trained model (its F), or None (from scratch). G always starts from scratch.

    Returns ((F, G, brightness), ((F_A's history, F_B's history), (G_A's history, G_B's history))).
    """
    X, Y_catalog, m = _features(df, bands, ref_band, config, filter_curves)
    Y = Y_catalog if Y is None else np.asarray(Y)
    return _train_model(build_model_func, X, Y, m, EPOCHS, BATCH_SIZE, pretraining)


def _location_scale(model, X, m, min_scale=1e-3):
    """
    Per-object p(z) parameters of features X and reference-band magnitudes m: F's prediction mu and the scale (floored
    at min_scale), in log(1 + z), and the degrees of freedom nu, from G's variance and degrees of freedom.
    """
    mean_model, variance_model, brightness = model
    mu = np.log1p(mean_model.predict(X, batch_size=4096, verbose=0).ravel()).astype(np.float64)
    outputs = variance_model.predict(with_brightness(X, m, brightness), batch_size=4096, verbose=0)
    return (mu, *_scale_nu(outputs, min_scale))


def _head_input(net, X):
    """The input of a network's last Dense layer (the features its output is a linear function of), for features X."""
    head = next(layer for layer in reversed(net.layers) if isinstance(layer, layers.Dense))
    return models.Model(net.inputs[0], head.input).predict(X, batch_size=4096, verbose=0)


def latent(model, X, m):
    """
    The latent representation of features X (and reference-band magnitudes m, G's brightness) the copula works in:
    the inputs of the last Dense layers of F_A, F_B, G_A and G_B, concatenated, shape (N, n_units). Units that are
    always zero (dead ReLUs) are included.

    Two networks trained apart weight their weak directions differently, and the copula's PCA whitening gives those as
    much weight as the strong ones; concatenating them averages part of that noise out of the similarity of two
    objects (on held-out sets, n(z) chi2/dof about 10% lower with F_A, F_B and G than with F_A's latents alone).
    """
    X_G = with_brightness(X, m, model[2])
    return np.hstack([_head_input(net, X) for net in _halves(model[0], "F")]
                     + [_head_input(net, X_G) for net in _halves(model[1], "G")])


def _predict(model, X, m, ids=None, zmax=DEFAULT_ZMAX, min_scale=1e-3):
    """
    p(z) of features X and reference-band magnitudes m with a trained model (F, G, brightness): a Student-t in
    log(1 + z) with F's prediction as location and G's variance and degrees of freedom (the scale floored at
    min_scale), truncated to z in [0, zmax] (see package_pdfs).
    """
    return package_pdfs(*_location_scale(model, X, m, min_scale), ids=ids, zmax=zmax)


def predict(
    model, df, bands, ref_band, config=DEFAULT_FEATURE_CONFIG, filter_curves=None, ids=None, zmax=DEFAULT_ZMAX
):
    """
    Predict p(z) for a catalogue with a trained model (F, G, brightness): a Student-t in log(1 + z) around F's
    prediction, with G's variance and degrees of freedom for each object (G also sees its ref_band magnitude),
    truncated to z in [0, zmax].

    df: the catalogue (see znn.io.read_catalog).
    bands, ref_band, config, filter_curves: the feature settings the model was trained with, as for catalog_to_XY;
        load_model_file returns them as a dict to pass as **features.
    ids: per-object identifiers for the p(z). Defaults to the sample order index (0..N-1).

    The p(z) is predicted on the photometry as given: G's variance already includes the photometric noise of the data
    it was trained on.

    Returns the p(z), as a qp interp_irregular Ensemble with zmode, zmean and zstd in its ancil (or the fallback
    DataFrame, see package_pdfs).
    """
    X, _, m = _features(df, bands, ref_band, config, filter_curves)
    return _predict(model, X, m, ids=ids, zmax=zmax)


def save_model_file(path, model, bands, ref_band, config):
    """
    Save a trained model and everything needed to rebuild its inputs into a single pickle file.

    model: (F, G, brightness), as returned by train_model.
    bands, ref_band, config: the feature settings the model was trained with (see znn.catalog_to_XY). The filter
        curves are loaded and stored too, so estimation does not depend on the filter files still existing.

    F and G are stored as their architecture (JSON) and weights rather than pickled Keras objects.
    """
    mean_model, variance_model, brightness = model
    payload = {
        "mean": {"architecture": mean_model.to_json(), "weights": mean_model.get_weights()},
        "variance": {"architecture": variance_model.to_json(), "weights": variance_model.get_weights()},
        "brightness": {k: float(v) for k, v in brightness.items()},
        "features": {
            "bands": bands,
            "ref_band": ref_band,
            "config": config,
            "filter_curves": load_filter_curves(bands),
        },
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def _from_json(network):
    model = tf.keras.models.model_from_json(network["architecture"])
    model.set_weights(network["weights"])
    return model


def load_model_file(path):
    """
    Load a model saved with save_model_file.

    Returns (model, features): model is (F, G, brightness), and features holds the stored settings as keyword
    arguments for predict (and catalog_to_XY), i.e. ``pz = predict(model, df, **features)``.
    """
    with open(path, "rb") as f:
        payload = pickle.load(f)
    model = (_from_json(payload["mean"]), _from_json(payload["variance"]), payload["brightness"])
    return model, payload["features"]


def load_pretrained(name=DEFAULT_PRETRAINING):
    """
    A pre-trained F: one shipped with znn (name, e.g. "popcosmos", in PRETRAINED_DIR) or the path of a .keras file.
    Inputs must be built with the feature config it was trained with, the default one for "popcosmos".
    """
    path = name if name.endswith(".keras") else os.path.join(PRETRAINED_DIR, f"{name}.keras")
    return tf.keras.models.load_model(path)
