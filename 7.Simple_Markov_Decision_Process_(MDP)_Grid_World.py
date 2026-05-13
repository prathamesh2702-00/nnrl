import numpy as np

# Grid
grid = np.array([
    [0, 0, 0],
    [0, -1, 1]
])

# States
states = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]

# Actions
actions = ['up', 'down', 'left', 'right']

# Rewards
rewards = {
    (1,2): 1,
    (1,1): -1
}

# Example transition
state = (0,0)
action = 'right'

if action == 'right':
    next_state = (0,1)

reward = rewards.get(next_state, 0)

print("Next State:", next_state)
print("Reward:", reward)