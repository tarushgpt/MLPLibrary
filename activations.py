import numpy as np

class Relu:
    def activate(self, z):
        return np.maximum(z, 0)
    def activateprime(self, z):
        return (z > 0).astype(float)

class Tanh:
    def activate(self, z):
        return (np.exp(z) - np.exp(-z))/(np.exp(z) + np.exp(-z))
    def activateprime(self, z):
        return 1-self.activate(z)**2

class Sigmoid:
    def activate(self, z):
        return 1/(1+np.exp(-z))
    def activateprime(self, z):
        return self.activate(z) * (1-self.activate(z))