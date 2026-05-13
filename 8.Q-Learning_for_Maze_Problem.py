import numpy as np
import random

# Q-table
Q = np.zeros((5, 5))

# Parameters
alpha = 0.1
gamma = 0.9
epsilon = 0.1

# Training
for episode in range(100):
    state = 0
    
    while state != 4:
        if random.uniform(0,1) < epsilon:
            action = random.randint(0,4)
        else:
            action = np.argmax(Q[state])
        
        next_state = action
        
        reward = 1 if next_state == 4 else 0
        
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state, action]
        )
        
        state = next_state

print(Q)