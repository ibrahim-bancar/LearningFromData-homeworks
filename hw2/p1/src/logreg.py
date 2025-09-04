import numpy as np
from typing import Optional, Tuple, Union

class LogisticRegression:
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        C: float = 1.0,
        penalty: str = 'l2',
        random_state: Optional[int] = None
    ):
        """
        Logistic Regression classifier using gradient descent.

        Parameters
        ----------
        learning_rate : float
            Learning rate for gradient descent.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance for convergence.
        C : float
            Inverse of regularization strength.
        penalty : str
            Type of regularization ('l2' or 'none').
        random_state : Optional[int]
            Seed for random initialization.
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.C = C
        self.penalty = penalty
        self.random_state = random_state

        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.classes_: Optional[np.ndarray] = None

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Numerically-stable sigmoid function."""
        #########################################################
        return 1 / (1 + np.exp(-z))
        #########################################################

        

    def _compute_gradient(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float
    ) -> Tuple[np.ndarray, float]:
        """
        Compute gradient of loss w.r.t. weights and bias.

        Returns
        -------
        weight_grad : np.ndarray
            Gradient w.r.t. weights.
        bias_grad : float
            Gradient w.r.t. bias.
        """
        #########################################################
        
        n_samples = X.shape[0]
        
        import numpy as np
from typing import Optional, Tuple, Union

class LogisticRegression:
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        C: float = 1.0,
        penalty: str = 'l2',
        random_state: Optional[int] = None
    ):
        """
        Logistic Regression classifier using gradient descent.

        Parameters
        ----------
        learning_rate : float
            Learning rate for gradient descent.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance for convergence.
        C : float
            Inverse of regularization strength.
        penalty : str
            Type of regularization ('l2' or 'none').
        random_state : Optional[int]
            Seed for random initialization.
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.C = C
        self.penalty = penalty
        self.random_state = random_state

        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.classes_: Optional[np.ndarray] = None

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Numerically-stable sigmoid function."""
        #########################################################
        return 1 / (1 + np.exp(-z))
        #########################################################

        

    def _compute_gradient(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float
    ) -> Tuple[np.ndarray, float]:
        """
        Compute gradient of loss w.r.t. weights and bias.

        Returns
        -------
        weight_grad : np.ndarray
            Gradient w.r.t. weights.
        bias_grad : float
            Gradient w.r.t. bias.
        """
        #########################################################
        #
        n_samples = X.shape[0]
        
        import numpy as np
from typing import Optional, Tuple, Union

class LogisticRegression:
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        C: float = 1.0,
        penalty: str = 'l2',
        random_state: Optional[int] = None
    ):
        """
        Logistic Regression classifier using gradient descent.

        Parameters
        ----------
        learning_rate : float
            Learning rate for gradient descent.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance for convergence.
        C : float
            Inverse of regularization strength.
        penalty : str
            Type of regularization ('l2' or 'none').
        random_state : Optional[int]
            Seed for random initialization.
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.C = C
        self.penalty = penalty
        self.random_state = random_state

        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.classes_: Optional[np.ndarray] = None

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Numerically-stable sigmoid function."""
        #########################################################
        return 1 / (1 + np.exp(-z))
        #########################################################

        

    def _compute_gradient(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float
    ) -> Tuple[np.ndarray, float]:
        """
        Compute gradient of loss w.r.t. weights and bias.

        Returns
        -------
        weight_grad : np.ndarray
            Gradient w.r.t. weights.
        bias_grad : float
            Gradient w.r.t. bias.
        """
        #########################################################
        n_samples = X.shape[0]
        
        # Predicted probabilities using current weights and bias
        y_pred = self._sigmoid(np.dot(X,weights) + bias)
    
        error = y_pred - y
    
        # Gradient with respect to weights
        weight_grad = (1 / n_samples) * np.dot(X.T, error)
    
        # Gradient with respect to bias
        bias_grad = (1 / n_samples) * np.sum(error)
    
        return weight_grad, bias_grad
        
        #########################################################


        

    def _compute_loss(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float
    ) -> float:
        """
        Compute logistic loss with optional L2 regularization.

        Returns
        -------
        float
            Loss value.
        """
        #########################################################
        
        n_samples = X.shape[0]

        # Predictions
        y_pred = self._sigmoid(np.dot(X,weights) + bias)
    
        # Binary cross-entropy loss
        ce_loss = - (1 / n_samples) * np.sum(
            y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred)
        )
    
        # L2 regularization check
        if self.penalty == 'l2':
            l2_term = (1 / (2 * self.C)) * np.sum(weights ** 2)
            loss = ce_loss + l2_term
        else:
            loss = ce_loss
    
        return loss

        #########################################################




    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """
        Train logistic regression classifier.

        Parameters
        ----------
        X : np.ndarray
            Training features, shape (n_samples, n_features).
        y : np.ndarray
            Training labels (0 or 1), shape (n_samples,).

        Returns
        -------
        self : LogisticRegression
            The trained model.
        """
        
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0

        prev_loss = float('inf')

        #########################################################
        for i in range(self.max_iter):
            # Compute gradients of weights and bias
            weight_grad, bias_grad = self._compute_gradient(X, y, self.weights, self.bias)
    
            # If L2 regularization is used, add regularization term to weight gradient
            if self.penalty == 'l2':
                weight_grad += (1 / self.C) * self.weights 
    
            # Update weights and bias
            self.weights -= self.learning_rate * weight_grad
            self.bias -= self.learning_rate * bias_grad
    
            # Current loss
            loss = self._compute_loss(X, y, self.weights, self.bias)
    
            # Early stopping
            if abs(prev_loss - loss) < self.tol:
                break
    
            prev_loss = loss

        ########################################################
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability estimates for input samples.

        Parameters
        ----------
        X : np.ndarray
            Input features.

        Returns
        -------
        np.ndarray
            Class probabilities, shape (n_samples, 2).
        """
        #########################################################
        # Get predictions
        z = np.dot(X, self.weights) + self.bias
        prob_1 = self._sigmoid(z)
        prob_0 = 1 - prob_1
    
        return np.stack([prob_0, prob_1], axis=1)
        #########################################################

        

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary class labels.

        Parameters
        ----------
        X : np.ndarray
            Input features.

        Returns
        -------
        np.ndarray
            Predicted labels (0 or 1).
        """
        #########################################################
        proba = self.predict_proba(X)[:, 1]
    
        # Apply threshold to determine class label
        return (proba >= 0.5).astype(int)
        #########################################################

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute accuracy score.

        Parameters
        ----------
        X : np.ndarray
            Test features.
        y : np.ndarray
            True labels.

        Returns
        -------
        float
            Accuracy.
        """
        #########################################################
        # Predictions
        y_pred = self.predict(X)
        
        return np.mean(y_pred == y)

        #########################################################

       

    def get_params(self) -> dict:
        """
        Return model parameters.

        Returns
        -------
        dict
            Parameter dictionary.
        """
        return {
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "C": self.C,
            "penalty": self.penalty,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "LogisticRegression":
        """
        Set model parameters.

        Parameters
        ----------
        params : dict
            Parameters to set.

        Returns
        -------
        self : LogisticRegression
            Updated instance.
        """
        for key, value in params.items():
            setattr(self, key, value)
        return self
