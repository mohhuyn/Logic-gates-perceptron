# -*- coding: utf-8 -*-
"""
Logic gates with a perceptron
=============================

This script trains a perceptron, written with NumPy only, to learn logic gates.

1. NOT, OR, AND, NOR, NAND: one perceptron is enough, because one straight
   line (one point for NOT) can separate the answers 0 and 1.
2. XOR, XNOR: one perceptron is not enough, because no straight line can
   separate the answers. They are built with two layers of perceptrons:

       XOR  = AND(OR, NAND)
       XNOR = OR(AND, NOR)

For each gate, the script prints the weights, the errors per epoch and the
predictions, then plots the errors and the separation.

Created on Mon Dec 28 16:43:19 2026

@author: belbekri.mb
"""

import numpy as np 
import matplotlib.pyplot as plt




class Perceptron:
    """
    Perceptron classifier for two classes, labelled 0 and 1.

    Parameters
    ----------
    eta : float
        Learning rate, between 0.0 and 1.0.
    n_iter : int
        Number of epochs (full passes over the training data).

    Attributes
    ----------
    w_ : 1D array
        Weights after fitting. w_[0] is the bias.
    errors_ : list
        Number of mistakes made during each epoch.
    """

    def __init__(self, eta=0.01, n_iter=10):
        self.eta = eta
        self.n_iter = n_iter

    def fit(self, X, y):
        """
        Learn the weights.

        X : array of shape [n_samples, n_features]
        y : array of shape [n_samples], with values -1 or 1
        """
        self.w_ = np.zeros(1 + X.shape[1])
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
        return self

    def net_input(self, X):
        """Compute the score z = w . x + b."""
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        """Return 1 if the score is positive or zero, otherwise -1."""
        return np.where(self.net_input(X) >= 0.0, 1,0 )

#%%
# 1.NOT Gate

X = np.array([[0],[1]])
y = np.array([1,0])
# 2. Training
p_not = Perceptron(eta=0.5, n_iter=10)
p_not.fit(X, y)

# 3. Results
print('Weights (bias first):', p_not.w_)
print('Errors per epoch:', p_not.errors_)
print('Predictions:', p_not.predict(X))
print('Expected:   ', y)
# 4. Errors per epoch
plt.plot(range(1, len(p_not.errors_) + 1), p_not.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Score and separation point
x = np.linspace(-0.5, 1.5, 50)
z = p_not.w_[1] * x + p_not.w_[0]
limit = -p_not.w_[0] / p_not.w_[1]        # where z = 0

plt.plot(x, z, color='black', label='score z')
plt.axhline(0, color='gray')
plt.axvline(limit, color='blue', linestyle='--', label='separation')
plt.scatter([0], [0], color='green', marker='o', label='x = 0, answer 1')
plt.scatter([1], [0], color='red', marker='x', label='x = 1, answer 0')
plt.xlabel('x')
plt.ylabel('z')
plt.title('NOT gate')
plt.legend()
plt.show()

#%%
#  OR Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 1])

# 2. Training
p_or = Perceptron(eta=0.5, n_iter=10)
p_or.fit(X, y)

# 3. Results
print('Weights (bias first):', p_or.w_)
print('Errors per epoch:', p_or.errors_)
print('Predictions:', p_or.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_or.errors_) + 1), p_or.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Points and separation line
s = np.linspace(-0.5, 1.5, 50)
line = -(p_or.w_[1] * s + p_or.w_[0]) / p_or.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line, color='black', label='separation')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.title('OR gate')
plt.legend()
plt.show()

#%%

#  AND Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

# 2. Training
p_and = Perceptron(eta=0.5, n_iter=10)
p_and.fit(X, y)

# 3. Results
print('Weights (bias first):', p_and.w_)
print('Errors per epoch:', p_and.errors_)
print('Predictions:', p_and.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_and.errors_) + 1), p_and.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Points and separation line
s = np.linspace(-0.5, 1.5, 50)
line = -(p_and.w_[1] * s + p_and.w_[0]) / p_and.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line, color='black', label='separation')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('AND gate')
plt.grid()
plt.legend()
plt.show()
#%%

#  NOR Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([1, 0, 0, 0])

# 2. Training
p_nor = Perceptron(eta=0.5, n_iter=10)
p_nor.fit(X, y)

# 3. Results
print('Weights (bias first):', p_nor.w_)
print('Errors per epoch:', p_nor.errors_)
print('Predictions:', p_nor.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_nor.errors_) + 1), p_nor.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Points and separation line
s = np.linspace(-0.5, 1.5, 50)
line = -(p_nor.w_[1] * s + p_nor.w_[0]) / p_nor.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line, color='black', label='separation')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.title('NOR gate')
plt.legend()
plt.show()

#%%

#  NAND Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([1, 1, 1, 0])

# 2. Training
p_nand = Perceptron(eta=0.5, n_iter=10)
p_nand.fit(X, y)

# 3. Results
print('Weights (bias first):', p_nand.w_)
print('Errors per epoch:', p_nand.errors_)
print('Predictions:', p_nand.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_nand.errors_) + 1), p_nand.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Points and separation line
s = np.linspace(-0.5, 1.5, 50)
line = -(p_nand.w_[1] * s + p_nand.w_[0]) / p_nand.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line, color='black', label='separation')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.title('NAND gate')
plt.legend()
plt.show()

#%%

#  XOR Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# 2. Training: one perceptron alone cannot learn it
p_xor = Perceptron(eta=0.5, n_iter=10)
p_xor.fit(X, y)

# 3. Results
print('Weights (bias first):', p_xor.w_)
print('Errors per epoch:', p_xor.errors_)
print('Predictions:', p_xor.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_xor.errors_) + 1), p_xor.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Two layers: XOR = AND(OR, NAND)
layer1 = np.column_stack([p_or.predict(X), p_nand.predict(X)])
print('Predictions with two layers:', p_and.predict(layer1))
print('Expected:                   ', y)

# 6. Points and separation lines
s = np.linspace(-0.5, 1.5, 50)
line1 = -(p_or.w_[1] * s + p_or.w_[0]) / p_or.w_[2]
line2 = -(p_nand.w_[1] * s + p_nand.w_[0]) / p_nand.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line1, color='black', label='separation OR')
plt.plot(s, line2, color='blue', label='separation NAND')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.title('XOR gate')
plt.legend()
plt.show()

#%%

#  XNOR Gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([1, 0, 0, 1])

# 2. Training: one perceptron alone cannot learn it
p_xnor = Perceptron(eta=0.5, n_iter=10)
p_xnor.fit(X, y)

# 3. Results
print('Weights (bias first):', p_xnor.w_)
print('Errors per epoch:', p_xnor.errors_)
print('Predictions:', p_xnor.predict(X))
print('Expected:   ', y)

# 4. Errors per epoch
plt.plot(range(1, len(p_xnor.errors_) + 1), p_xnor.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of errors')
plt.show()

# 5. Two layers: XNOR = OR(AND, NOR)
layer1 = np.column_stack([p_and.predict(X), p_nor.predict(X)])
print('Predictions with two layers:', p_or.predict(layer1))
print('Expected:                   ', y)

# 6. Points and separation lines
s = np.linspace(-0.5, 1.5, 50)
line1 = -(p_and.w_[1] * s + p_and.w_[0]) / p_and.w_[2]
line2 = -(p_nor.w_[1] * s + p_nor.w_[0]) / p_nor.w_[2]

plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', marker='x', label='0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', marker='o', label='1')
plt.plot(s, line1, color='black', label='separation AND')
plt.plot(s, line2, color='blue', label='separation NOR')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.title('XNOR gate')
plt.legend()
plt.show()