import numpy as np
from typing import Optional, Tuple

class SVM:
    def __init__(
        self,
        C: float = 1.0,
        tol: float = 1e-3,
        max_passes: int = 5,
        max_iter: int = 1000,
        random_state: Optional[int] = None,
    ):
        """
        Simplified SVM classifier using SMO for linear kernel.

        Parameters
        ----------
        C : float
            Regularization parameter.
        tol : float
            Numerical tolerance.
        max_passes : int
            Maximum number of passes over alpha pairs without changes before stopping.
        max_iter : int
            Maximum number of total iterations.
        random_state : int, optional
            Seed for reproducibility.
        """
        self.C = C
        self.tol = tol
        self.max_passes = max_passes
        self.max_iter = max_iter
        self.random_state = random_state

        self.alpha = None
        self.b = 0.0
        self.w = None
        self.X = None
        self.y = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM":
        """
        Fit the SVM model on training data.

        Parameters
        ----------
        X : np.ndarray
            Training features of shape (n_samples, n_features).
        y : np.ndarray
            Training labels of shape (n_samples,), should be -1 or 1.

        Returns
        -------
        self : SVM
            Fitted classifier.
        """
        #########################################################
        self.X = X
        self.y = y.copy()
        n_samples, n_features = X.shape
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        self.alpha = np.zeros(n_samples)
        self.b = 0.0
        passes = 0
        it = 0
        
         # Training loop: keep going until max_passes or max_iter is reached
        while passes < self.max_passes and it < self.max_iter:
            num_changed = 0
        
            for i in range(n_samples):
                xi, yi = X[i], y[i]
                fxi = np.sum(self.alpha * self.y * (self.X @ xi)) + self.b
                Ei = fxi - yi
        
                # Check if example violates KKT conditions
                if (yi * Ei < -self.tol and self.alpha[i] < self.C) or \
                   (yi * Ei > self.tol and self.alpha[i] > 0):
        
                    # Randomly select second index j ≠ i
                    j = np.random.choice([_ for _ in range(n_samples) if _ != i])
                    xj, yj = X[j], y[j]
                    fxj = np.sum(self.alpha * self.y * (self.X @ xj)) + self.b
                    Ej = fxj - yj
        
                    alpha_i_old = self.alpha[i]
                    alpha_j_old = self.alpha[j]
        
                    if yi != yj:
                        L = max(0, self.alpha[j] - self.alpha[i])
                        H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
                    else:
                        L = max(0, self.alpha[i] + self.alpha[j] - self.C)
                        H = min(self.C, self.alpha[i] + self.alpha[j])
                    if L == H:
                        continue
        
                    # Compute eta (second derivative of objective)
                    eta = 2 * xi @ xj - xi @ xi - xj @ xj
                    if eta >= 0:
                        continue
        
                    self.alpha[j] -= yj * (Ei - Ej) / eta
                    self.alpha[j] = np.clip(self.alpha[j], L, H)
                    if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                        continue
        
                    self.alpha[i] += yi * yj * (alpha_j_old - self.alpha[j])
        
                    # Update threshold b using either b1 or b2
                    b1 = self.b - Ei \
                        - yi * (self.alpha[i] - alpha_i_old) * (xi @ xi) \
                        - yj * (self.alpha[j] - alpha_j_old) * (xi @ xj)
                    b2 = self.b - Ej \
                        - yi * (self.alpha[i] - alpha_i_old) * (xi @ xj) \
                        - yj * (self.alpha[j] - alpha_j_old) * (xj @ xj)
        
                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2
        
                    num_changed += 1
        
            passes = passes + 1 if num_changed == 0 else 0
            it += 1
        
        # Final weight vector for linear decision boundary
        self.w = ((self.alpha * self.y)[:, None] * self.X).sum(axis=0)
        #########################################################
        return self

    def _pick_other_index(self, i: int, n: int) -> int:
        """
        Pick a random index j ≠ i.

        Parameters
        ----------
        i : int
            First index.
        n : int
            Total number of samples.

        Returns
        -------
        j : int
            Second index.
        """
        j = i
        while j == i:
            j = np.random.randint(0, n)
        return j

    def _decision(self, x: np.ndarray) -> float:
        """
        Internal helper to compute decision function.

        Parameters
        ----------
        x : np.ndarray
            Input sample.

        Returns
        -------
        float
            Raw decision function value.
        """
        #########################################################
        return np.dot(self.w, x) + self.b
        #########################################################

        

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute decision function values.

        Parameters
        ----------
        X : np.ndarray
            Input features.

        Returns
        -------
        np.ndarray
            Decision function values.
        """
        #########################################################
        return X @ self.w + self.b
        #########################################################


    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : np.ndarray
            Input features.

        Returns
        -------
        np.ndarray
            Predicted labels (-1 or 1).
        """
        return np.sign(self.decision_function(X))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute accuracy of predictions.

        Parameters
        ----------
        X : np.ndarray
            Input features.
        y : np.ndarray
            True labels.

        Returns
        -------
        float
            Accuracy score.
        """
        #########################################################
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
        #########################################################
    
