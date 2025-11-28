import numpy as np
from activations import Tanh, Sigmoid, Relu

class HiddenLayer:
    def __init__(self, weights, bias, activation):
        self.W = weights
        self.b = bias
        self.act = activation

    def forward(self, h):
        self.h_prev = h
        self.z = self.W @ h + self.b
        self.h = self.act.activate(self.z)
        return self.h

    def backward(self, dL_dh):
        dL_dz = dL_dh * self.act.activateprime(self.z)
        self.dW = dL_dz @ self.h_prev.T
        self.db = dL_dz
        return self.W.T @ dL_dz


    def update(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db

class OutputLayer:
    def __init__(self, weights, bias, activation):
        self.W = weights
        self.b = bias
        self.act = activation
    
    def forward(self, h):
        self.h_prev = h
        self.z = self.W @ h + self.b
        self.y_car = self.act.activate(self.z)
        return self.y_car

    def backward(self, t):
        dL_dh = self.y_car - t
        dL_dz = dL_dh * self.act.activateprime(self.z)
        self.dW = dL_dz @ self.h_prev.T
        self.db = dL_dz
        return self.W.T @ dL_dz

    def update(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db
