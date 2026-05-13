import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

# Load dataset
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=5000)

# Padding
X_train = pad_sequences(X_train, maxlen=100)
X_test = pad_sequences(X_test, maxlen=100)

# Build model
model = Sequential([
    Embedding(5000, 32, input_length=100),
    SimpleRNN(32),
    Dense(1, activation='sigmoid')
])

# Compile
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=3, batch_size=64)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)