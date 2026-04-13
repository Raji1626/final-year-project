from typing import Tuple

import tensorflow as tf
from tensorflow.keras import Model, Sequential
from tensorflow.keras.layers import (
    Attention,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    Input,
    LSTM,
    MaxPooling1D,
)


def build_cnn_model(
    max_words: int, max_len: int, emb_dim: int, num_classes: int
) -> Model:
    model = Sequential(
        [
            Embedding(input_dim=max_words, output_dim=emb_dim, input_length=max_len),
            Conv1D(128, 5, activation="relu"),
            GlobalMaxPooling1D(),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def build_lstm_model(
    max_words: int, max_len: int, emb_dim: int, num_classes: int
) -> Model:
    model = Sequential(
        [
            Embedding(input_dim=max_words, output_dim=emb_dim, input_length=max_len),
            LSTM(128),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def build_bilstm_model(
    max_words: int, max_len: int, emb_dim: int, num_classes: int
) -> Model:
    inputs = Input(shape=(max_len,))
    x = Embedding(input_dim=max_words, output_dim=emb_dim, input_length=max_len)(
        inputs
    )
    x = Bidirectional(LSTM(128))(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def build_cnn_lstm_model(
    max_words: int, max_len: int, emb_dim: int, num_classes: int
) -> Model:
    model = Sequential(
        [
            Embedding(input_dim=max_words, output_dim=emb_dim, input_length=max_len),
            Conv1D(128, 5, activation="relu"),
            MaxPooling1D(pool_size=2),
            LSTM(128),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


class SelfAttentionWithCache(Attention):
    """
    Wrap Keras Attention to cache attention weights for later inspection.
    Used to highlight important tokens at inference time.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_attention_weights = None

    def _calculate_scores(self, query, key):
        # Delegate to base class private method if available, otherwise
        # rely on standard Attention call with return_attention_scores.
        scores = tf.matmul(query, key, transpose_b=True)
        dim = tf.cast(tf.shape(key)[-1], tf.float32)
        return scores / tf.math.sqrt(dim)

    def call(self, inputs, **kwargs):
        # Self-attention: [x, x]
        query, value = inputs
        scores = self._calculate_scores(query, value)
        weights = tf.nn.softmax(scores, axis=-1)
        self.last_attention_weights = weights
        return tf.matmul(weights, value)


def build_attention_lstm_model(
    max_words: int, max_len: int, emb_dim: int, num_classes: int
) -> Tuple[Model, SelfAttentionWithCache]:
    """
    Attention-based BiLSTM similar to the notebook, but with cached attention weights.
    """
    inputs = Input(shape=(max_len,), name="input_ids")
    x = Embedding(max_words, emb_dim, input_length=max_len, name="embedding")(inputs)
    x = Bidirectional(LSTM(128, return_sequences=True), name="bilstm")(x)
    attn_layer = SelfAttentionWithCache(name="attention")
    attn_output = attn_layer([x, x])
    x = GlobalAveragePooling1D(name="avg_pool")(attn_output)
    x = Dropout(0.5, name="dropout")(x)
    outputs = Dense(num_classes, activation="softmax", name="classifier")(x)

    model = Model(inputs, outputs, name="attention_bilstm")
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model, attn_layer

