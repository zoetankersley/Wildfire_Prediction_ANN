"""TensorFlow/Keras MLP for wildfire size-class classification (issue #10, part A).

The network predicts the merged NWCG size class stored in the TARGET column
(A, B, C, D-E, F-G) with a softmax output. Rare large-fire classes are handled
with optional class weights and focal loss (issue #11), and training stops on the
validation macro-F1 instead of the loss, because accuracy and loss are dominated
by the small-fire classes.
"""

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score,
)
from tensorflow import keras


@dataclass(frozen=True)
class ClassifierConfig:
    hidden_sizes: tuple[int, ...] = (64, 32)
    learning_rate: float = 0.001
    batch_size: int = 256
    loss: str = "ce"                # "ce" (cross-entropy) or "focal"
    focal_gamma: float = 2.0
    class_weight: str = "balanced"  # "none", "sqrt" or "balanced"
    dropout: float = 0.0
    weight_decay: float = 0.0
    batch_norm: bool = False
    max_epochs: int = 80
    patience: int = 10


def encode_labels(classes, labels):
    """Map class names to integer ids using the training class order."""
    index = {name: i for i, name in enumerate(classes)}
    labels = np.asarray(labels)
    unknown = sorted(set(labels.tolist()) - set(index))
    if unknown:
        raise ValueError(f"Labels not seen in training: {unknown}")
    return np.array([index[value] for value in labels], dtype=np.int32)


def class_weights(y_train, n_classes, mode):
    """Per-class loss weights computed from training labels only."""
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    balanced = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    if mode == "none":
        return np.ones(n_classes)
    if mode == "balanced":
        return balanced
    if mode == "sqrt":
        return np.sqrt(balanced)
    raise ValueError(f"Unknown class_weight mode: {mode}")


def classification_metrics(actual, predicted, n_classes):
    """Same headline metrics as the baselines, plus per-class recall and the confusion matrix."""
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "per_class_recall": [
            float(v) for v in
            recall_score(actual, predicted, labels=labels, average=None, zero_division=0)
        ],
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def build_classifier(input_size, n_classes, config):
    """Fully connected network that outputs one logit per size class."""
    layers = [keras.Input(shape=(input_size,))]
    for width in config.hidden_sizes:
        layers.append(keras.layers.Dense(width))
        if config.batch_norm:
            layers.append(keras.layers.BatchNormalization())
        layers.append(keras.layers.ReLU())
        if config.dropout:
            layers.append(keras.layers.Dropout(config.dropout))
    layers.append(keras.layers.Dense(n_classes))
    return keras.Sequential(layers)


def focal_loss(gamma):
    """Focal loss on logits: down-weights easy (usually small-fire) examples."""
    def loss(y_true, logits):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        log_prob = tf.nn.log_softmax(logits, axis=-1)
        log_pt = tf.gather(log_prob, y_true, batch_dims=1)
        return -tf.pow(1.0 - tf.exp(log_pt), gamma) * log_pt
    return loss


class MacroF1Stopping(keras.callbacks.Callback):
    """Track validation macro-F1 each epoch, stop after `patience` epochs without
    improvement, and restore the best weights."""

    def __init__(self, x_val, y_val, n_classes, patience):
        super().__init__()
        self.x_val, self.y_val = x_val, y_val
        self.labels = list(range(n_classes))
        self.patience = patience

    def on_train_begin(self, logs=None):
        self.best, self.best_weights, self.wait = -1.0, None, 0
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        logits = self.model(self.x_val, training=False).numpy()
        score = float(f1_score(
            self.y_val, logits.argmax(axis=1), labels=self.labels,
            average="macro", zero_division=0,
        ))
        self.history.append({
            "epoch": epoch + 1,
            "train_loss": float((logs or {}).get("loss", float("nan"))),
            "val_macro_f1": score,
        })
        if score > self.best + 1e-9:
            self.best, self.best_weights, self.wait = score, self.model.get_weights(), 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def fit_classifier(x_train, y_train, x_val, y_val, n_classes, config, seed):
    """Fit with AdamW and keep the weights with the best validation macro-F1."""
    keras.utils.set_random_seed(seed)
    weights = class_weights(y_train, n_classes, config.class_weight)
    sample_weight = weights[y_train].astype("float32")
    with tf.device("/CPU:0"):
        model = build_classifier(x_train.shape[1], n_classes, config)
        loss = (
            focal_loss(config.focal_gamma) if config.loss == "focal"
            else keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        )
        model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=config.learning_rate, weight_decay=config.weight_decay,
            ),
            loss=loss,
        )
        stopper = MacroF1Stopping(x_val, y_val, n_classes, config.patience)
        model.fit(
            x_train, y_train, sample_weight=sample_weight,
            batch_size=config.batch_size, epochs=config.max_epochs, shuffle=True,
            callbacks=[keras.callbacks.TerminateOnNaN(), stopper], verbose=0,
        )

    history = stopper.history
    for epoch in history:
        if not np.isfinite([epoch["train_loss"], epoch["val_macro_f1"]]).all():
            raise FloatingPointError(
                f"Non-finite training loss or validation macro-F1 at epoch {epoch['epoch']}"
            )
    best_epoch = max(history, key=lambda epoch: epoch["val_macro_f1"])["epoch"]
    return model, best_epoch, history


def predict_proba(model, inputs):
    """Class probabilities, one row per fire."""
    with tf.device("/CPU:0"):
        return tf.nn.softmax(model(inputs, training=False), axis=-1).numpy()


def predict_classes(model, inputs):
    """Predicted class ids, one per fire."""
    return predict_proba(model, inputs).argmax(axis=1)
