import numpy as np
from typing import Tuple, List
import random

class KMeans:
    def __init__(self, n_clusters: int, max_iter: int = 100, random_state: int = None):
        """
        Initialize K-means clustering algorithm.
        
        Args:
            n_clusters (int): Number of clusters
            max_iter (int): Maximum number of iterations
            random_state (int): Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        
    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        Initialize centroids using k-means + initialization.
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            
        Returns:
            np.ndarray: Initial centroids of shape (n_clusters, n_features)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
            
        n_samples, n_features = X.shape
        centroids = np.zeros((self.n_clusters, n_features))
        
        #########################################################
        # Randomly reorder the indices of examples
        randidx = np.random.permutation(n_samples)
    
        # Take the first K examples as centroids
        centroids = X[randidx[:self.n_clusters]]
        #########################################################
            
        return centroids
    
    def _assign_clusters(self, X: np.ndarray) -> np.ndarray:
        """
        Assign each data point to the nearest centroid.
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            
        Returns:
            np.ndarray: Cluster assignments for each data point
        """
        #########################################################
        # Compute the squared Euclidean distance from every point to every centroid
        # Subtract each centroid from each sample
        diff = X[:, np.newaxis, :] - self.centroids
    
        # Compute squared distance to each centroid
        dist_sq = np.sum(diff ** 2, axis=2)              
    
        # Assign each point to the nearest centroid (minimum distance)
        labels = np.argmin(dist_sq, axis=1)      
        #########################################################
        return labels
        
    
    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Update centroids based on current cluster assignments.
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            labels (np.ndarray): Current cluster assignments
            
        Returns:
            np.ndarray: Updated centroids
        """
        #########################################################
        n_clusters = self.n_clusters
        n_features = X.shape[1]
        new_centroids = np.zeros((n_clusters, n_features))
    
        for k in range(n_clusters):
            # Select all points assigned to cluster k
            cluster_points = X[labels == k]
    
            if cluster_points.shape[0] > 0:  
                # Centroid = arithmetic mean of the assigned points
                new_centroids[k] = np.mean(cluster_points, axis=0)
            else:
                # Empty cluster: retain old centroid
                new_centroids[k] = self.centroids[k]
        #########################################################

        return new_centroids
    
    def fit(self, X: np.ndarray) -> 'KMeans':
        """
        Fit the K-means clustering algorithm to the data.
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            
        Returns:
            self: The fitted KMeans instance
        """
        #########################################################
        X = np.asarray(X, dtype=float)

        # Initialise centroids (k-means++)
        self.centroids = self._initialize_centroids(X)
    
        for _ in range(self.max_iter):
            # Assign each sample to the nearest centroid
            labels = self._assign_clusters(X)
    
            # Re-compute centroids from current assignments
            new_centroids = self._update_centroids(X, labels)
    
            # Check for convergence (no centroid moved)
            is_same = True
            for j in range(len(self.centroids)):
                if not np.allclose(self.centroids[j], new_centroids[j]):
                    is_same = False
                    break
            if is_same:
                break
    
            self.centroids = new_centroids
    
        # Store final labels
        self.labels = labels
    
        #########################################################
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster assignments for new data.
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            
        Returns:
            np.ndarray: Cluster assignments for each data point
        """
        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")
            
        return self._assign_clusters(X)
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the K-means clustering algorithm to the data and return cluster assignments.
        """
        self.fit(X)
        return self.predict(X)
    
    def inertia_(self, X: np.ndarray) -> float:
        """
        Calculate the inertia (within-cluster sum of squares).
        
        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features)
            
        Returns:
            float: The inertia value
        """
        #########################################################
        X = np.asarray(X, dtype=float)
    
        # Use stored labels if X is the same data; otherwise re-assign
        if not hasattr(self, "labels") or len(self.labels) != X.shape[0]:
            labels = self._assign_clusters(X)
        else:
            labels = self.labels
    
        # Compute squared distance of each point to its assigned centroid
        sq_dist = []
        for i in range(X.shape[0]):
            point = X[i]
            centroid = self.centroids[labels[i]]
            diff = point - centroid
            sq = np.sum(diff ** 2)
            sq_dist.append(sq)
    
        # Inertia = within-cluster sum of squares
        inertia = sum(sq_dist)
        #########################################################
        return float(inertia)
