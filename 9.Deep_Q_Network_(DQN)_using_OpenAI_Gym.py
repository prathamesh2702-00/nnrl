import gym
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# Environment
env = gym.make("CartPole-v1")

# Model
model = Sequential([
    Dense(24, activation='relu', input_shape=(4,)),
    Dense(24, activation='relu'),
    Dense(2, activation='linear')
])

model.compile(optimizer='adam', loss='mse')

# One episode
state = env.reset()[0]
state = np.reshape(state, [1,4])

done = False

while not done:
    q_values = model.predict(state, verbose=0)
    action = np.argmax(q_values[0])
    
    next_state, reward, done, _, _ = env.step(action)
    next_state = np.reshape(next_state, [1,4])
    
    state = next_state

print("Game Finished")