import numpy as np
import matplotlib.pyplot as plt

# Input data
X = np.array([
    [2, 3],
    [1, 1],
    [2, 1],
    [3, 2]
])

# Labels
y = np.array([1, 0, 0, 1])

# Initialize weights and bias
w = np.zeros(2)
b = 0
lr = 0.1

# Training
for epoch in range(10):
    for i in range(len(X)):
        linear = np.dot(X[i], w) + b
        y_pred = 1 if linear >= 0 else 0
        
        error = y[i] - y_pred
        
        w = w + lr * error * X[i]
        b = b + lr * error

print("Weights:", w)
print("Bias:", b)

# Plot decision boundary
x1 = np.linspace(0, 4, 100)
x2 = -(w[0] * x1 + b) / w[1]

plt.scatter(X[:,0], X[:,1], c=y)
plt.plot(x1, x2)
plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Perceptron Decision Boundary")
plt.show()