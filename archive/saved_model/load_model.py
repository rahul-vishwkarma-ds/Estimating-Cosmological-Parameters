"""Load the saved cosmology models. CNNSummaryNet is copied from Final.ipynb, cell 40."""
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import tensorflow as tf
import keras
import bayesflow as bf

class CNNSummaryNet(tf.keras.Model):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        ## Layer 1 
        # 32 filters, kernel 3, activation ReLu
        self.conv1 = tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')
        self.pool1 = tf.keras.layers.MaxPooling1D(pool_size=2)

        ## Layer 2
        self.conv2 = tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')
        self.pool2 = tf.keras.layers.MaxPooling1D(pool_size=2)

        ## Layer 3
        self.conv3 = tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')
        self.global_pool = tf.keras.layers.GlobalAveragePooling1D()
        
        ### Outer layer
        self.dense = tf.keras.layers.Dense(latent_dim, activation='relu')

    def build(self, input_shape):
        
        # Build layers dynamically (important for BayesFlow)
        dummy_input = tf.zeros(input_shape)
        self.call(dummy_input)
        super().build(input_shape)

    def call(self, x):
        
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.global_pool(x)
        return self.dense(x)

    def compute_metrics(self, summary_variables, stage=None):
        outputs = self(summary_variables)
        return {"outputs": outputs}

    def compute_output_shape(self, input_shape):
        
        # Ensure input_shape is a tuple like (batch_size, sequence_length, channels)
        batch_size = input_shape[0] if isinstance(input_shape, tuple) else None
        return (batch_size, self.latent_dim)


# Saving only: record latent_dim so Keras can rebuild the network when the model is loaded.
CNNSummaryNet.get_config = lambda self: {"latent_dim": self.latent_dim}
CNNSummaryNet.from_config = classmethod(lambda cls, config: cls(latent_dim=config["latent_dim"]))


def save_model(approximator, path):
    # Saving only: BayesFlow 2.0.x rebuilds the standardization layers in the order listed here.
    # The notebook's dict comes back sorted by name, which swaps the layers, so record creation order.
    approximator.standardize = list(approximator.standardize_layers)
    approximator.save(path)


def load_model(path):
    """Return the BayesFlow approximator saved at path (cosmo_spline.keras is the final model)."""
    return keras.saving.load_model(path, custom_objects={"CNNSummaryNet": CNNSummaryNet})
