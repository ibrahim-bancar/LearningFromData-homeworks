import numpy as np

from typing import Callable, List, Tuple, Union


def random_search(objective_function: Callable[[np.ndarray], float], 
                  bounds: np.ndarray, n_iterations: int) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    """
    Performs randomized search using random directions to minimize a given objective function.
    """
    best = np.array([np.random.uniform(low, high) for low, high in bounds])
    best_eval = objective_function(best)
    history = [] 
    alpha = 0.5 # Step size
    n_dims = bounds.shape[0]
    num_samples = 100 # Number of random directions
    for i in range(n_iterations):  
        # Generate unit directions
        direction_matrix = np.random.randn(num_samples,n_dims)
        directions =  direction_matrix / np.linalg.norm(direction_matrix,axis = 1, keepdims= True)
        # Evaluate points along each direction
        w_candidates = [best - alpha * d for d in directions]
        evals = np.array([objective_function(w_val) for w_val in w_candidates])
        # Select the best candidate
        min_index = np.argmin(evals)
        best = w_candidates[min_index]
        best_eval = evals[min_index]
        history.append(best.copy())

    return best, best_eval, history

def coordinate_search(objective_function: Callable[[np.ndarray], float],
                      bounds: np.ndarray, n_iterations: int) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    """
    Performs coordinate-wise search on each axis direction (positive and negative) to minimize the function.
    """
    best = np.array([np.random.uniform(low, high) for low, high in bounds])
    best_eval = objective_function(best)
    history = []
    alpha = 0.5
    n_dims = bounds.shape[0]
    for i in range(n_iterations):
        # Construct basis vectors for coordinate directions
        directions_plus= np.eye(n_dims,n_dims)
        directions_minus= -np.eye(n_dims,n_dims)
        directions = np.concatenate((directions_plus,directions_minus),axis=0)
        # Evaluate candidates along coordinate directions
        w_candidates = [np.clip(best - alpha * d, bounds[:,0], bounds[:,1]) for d in directions]
        evals = np.array([objective_function(candidate) for candidate in w_candidates])
        min_index = evals.argmin()
        best = w_candidates[min_index]
        best_eval = evals[min_index]
        history.append(best.copy())
        
    return best, best_eval, history


class GradientDescent:
    def __init__(self, f: Callable[[np.ndarray], float], df: Callable[[np.ndarray], np.ndarray],
                 lr: Union[float, str] = 0.01, tol: float = 1e-6, n_iter: int = 1000):
        """
        Standard first-order gradient descent optimizer.
        """
        self.f = f
        self.df = df
        self.lr = lr
        self.tol = tol
        self.n_iter = n_iter

    def __call__(self, x0: np.ndarray) -> Tuple[np.ndarray, float, List[np.ndarray]]:
        x = x0.copy()
        history = [x.copy()]
        for i in range(self.n_iter):
            grad = self.df(x)
            if np.linalg.norm(grad)< self.tol:
                break
            if self.lr == "diminishing":
                lr_i = 1 / (i + 1)
            else:
                lr_i = self.lr
            x = x - lr_i * grad
            history.append(x.copy())

        f_x = self.f(x)
        return x, f_x, history
    

class CoordinateDescent:
    def __init__(self, f: Callable[[np.ndarray], float], df: Callable[[np.ndarray, int], float],
                 lr: Union[float, str] = 0.01, tol: float = 1e-6, n_iter: int = 1000):
        """
        Coordinate descent method where only one dimension is updated at a time.
        """
        self.f = f
        self.df = df
        self.lr = lr 
        self.tol = tol
        self.n_iter = n_iter

    def __call__(self, x0: np.ndarray) -> Tuple[np.ndarray, float, List[np.ndarray]]:
  

        x = x0.copy()
        history  = [x.copy()]
        dim = len(x)

        for i in range(1, self.n_iter + 1):
            j   = (i - 1) % dim                     
            eta = (1.0 / i) if self.lr == "diminishing" else self.lr

            grad_j = self.df(x, idx=j)      
            old_xj   = x[j]
            x[j]    -= eta * grad_j                
            history.append(x.copy())

            
            if abs(x[j] - old_xj) < self.tol:
                break

        f_x = self.f(x)
        return x, f_x, history

class NewtonsMethod:
    def __init__(self, f: Callable[[np.ndarray], float], df: Callable[[np.ndarray], np.ndarray], 
                 d2f: Callable[[np.ndarray], np.ndarray], tol: float = 1e-6, n_iter: int = 1000):
        """
        Newton's optimization method using both gradient and Hessian.
        """
        self.f = f
        self.df = df
        self.d2f = d2f
        self.tol = tol
        self.n_iter = n_iter

    def __call__(self, x0: np.ndarray) -> Tuple[np.ndarray, float, List[np.ndarray]]:
        
        x = x0
        history = [x]
        for i in range(self.n_iter):
            grad = self.df(x)
            hess = self.d2f(x)
            if np.linalg.norm(grad) < self.tol:
                break

            try:
                p = np.linalg.solve(hess, -grad)
            except np.linalg.LinAlgError:
                print("Hessian is singular or ill-conditioned at x =", x)
                break

            x = x + p
            history.append(x.copy())

        f_x = self.f(x)
        return x, f_x, history
    