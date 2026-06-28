from .constants import NUM_ASTROPARAMS, NUM_OUTPUTS, CLASSIFIER_MODEL_TYPE, REGRESSOR_MODEL_TYPE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

class Model:
    def __init__(self, layer_sizes, model_type, output_size=NUM_OUTPUTS):
        self.model_type = model_type
        self.layer_sizes = layer_sizes
        self.output_size = output_size

    def get_tf_model(self):
        model = Sequential()
        model.add(Input(shape=(NUM_ASTROPARAMS,)))
        model.add(tf.keras.layers.Normalization(axis=-1))
        for layer_size in self.layer_sizes:
            model.add(Dense(layer_size, activation="gelu"))
        if self.model_type == REGRESSOR_MODEL_TYPE:
            model.add(Dense(self.output_size, activation="linear"))
        elif self.model_type == CLASSIFIER_MODEL_TYPE:
            model.add(Dense(self.output_size, activation='sigmoid'))
        else:
            raise NotImplementedError("Model type not implemented")
        return model