import numpy as np


class LRModel:
    def __init__(self):
        self.w = None # weights will be stored here after training

    def fit(self, x, y):
        raise NotImplementedError("This method should be implemented by the subclass")
    def add_bias(self, x):
        """
        Add a bias (intercept) term by prepending a column of ones to the input features.
        """
        if len(x.shape) == 1:
            x = x.reshape(-1, 1)
        ones = np.ones((x.shape[0], 1))
        x_new = np.concatenate((ones, x), axis=1) # concatenate with input
        return x_new

    def predict(self, x):
        """
        Predict the target values using the learned weights.
        """
        X_augmented = self.add_bias(x) 
        return X_augmented @ self.w

    



class LeastSquares(LRModel):
    def __init__(self):
        pass

    def fit(self, x, y):
        """
        Predict the target values using the learned weights.
        """
        X_augmented = self.add_bias(x) # add bias term
        self.w = np.linalg.inv(X_augmented.T @ X_augmented) @ X_augmented.T @ y


        
class RidgeRegression(LRModel):
    def __init__(self, lambd=1.0):
        super().__init__()
        self.lambd = lambd  # regularization strength

    def fit(self, x, y):
        """
        Predict the target values using the learned weights.
        """
        X_augmented = self.add_bias(x)
        n_features = X_augmented.shape[1]
        I = np.eye(n_features)
        I[0,0] = 0 # do not regularize the bias term

        self.w = np.linalg.inv(X_augmented.T @ X_augmented + self.lambd * I) @ (X_augmented.T @ y)




class LassoRegression(LRModel):
    def __init__(self, alpha=1.0, lr=0.01, epochs=1000):
        super().__init__()
        self.alpha = alpha # L1 regularization strength
        self.lr = lr # learning rate
        self.epochs = epochs # number of iterations

    def fit(self, x, y):
        """
        Predict the target values using the learned weights.
        """
        X_augmented = self.add_bias(x)
        n_samples = X_augmented.shape[0]
        n_features = X_augmented.shape[1]
        self.w = np.zeros(n_features) # initialize weights

        for epoch in range(self.epochs):
            y_pred = X_augmented @ self.w
            y = y.flatten()
            error = y_pred - y
            grad = (2 / n_samples) * (X_augmented.T @ error)  # gradient of MSE
            subgrad = self.alpha * np.sign(self.w) # subgradient of L1
            subgrad[0] = 0   # no regularization on bias
            self.w -= self.lr * (grad + subgrad) # gradient descent update
       

        


class ElasticNetRegression(LRModel):
    def __init__(self, alpha=1.0, l1_ratio=0.5, lr=0.01, epochs=1000):
        super().__init__()   
        self.alpha = alpha  # total regularization strength  
        self.l1_ratio = l1_ratio # ratio between L1 and L2
        self.lr = lr
        self.epochs = epochs

    def fit(self, x, y):
        """
        Fit model using subgradient descent for Elastic Net (combined L1 and L2).
        """
        X_augmented = self.add_bias(x)
        n_samples = X_augmented.shape[0]
        n_features = X_augmented.shape[1]
        self.w = np.zeros(n_features)

        for _ in range(self.epochs):
            y_pred = X_augmented @ self.w
            y = y.flatten()
            error = y_pred - y
            grad = (2 / n_samples) * (X_augmented.T @ error)   # MSE gradient
            # Regularization gradients
            l1_term = self.alpha * self.l1_ratio * np.sign(self.w)
            l2_term = 2 * self.alpha * (1 - self.l1_ratio) * self.w
            l1_term[0] = 0  # no L1 on bias
            l2_term[0] = 0  # no L2 on bias

            grad += l1_term + l2_term
            self.w -= self.lr * grad # update weights
        

        
