import tensorflow as tf
from tensorflow.keras import layers
import numpy as np

# Generator
generator = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(100,)),
    layers.Dense(784, activation='sigmoid')
])

# Discriminator
discriminator = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(1, activation='sigmoid')
])

# Compile discriminator
discriminator.compile(optimizer='adam',
                      loss='binary_crossentropy')

# GAN model
discriminator.trainable = False

gan = tf.keras.Sequential([generator, discriminator])

gan.compile(optimizer='adam',
            loss='binary_crossentropy')

# Dummy training
noise = np.random.normal(0, 1, (10, 100))
fake_images = generator.predict(noise)

print(fake_images.shape)