import numpy as np
from sklearn.preprocessing import StandardScaler


class PCA:
    def __init__(self, n_components=None):
        """
        Initialize PCA with specified number of components.
        
        Args:
            n_components (int, optional): Number of components to keep. If None, all components are kept.
        """
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        self.scaler = StandardScaler()
        
    def fit(self, X):
        """
        Fit the PCA model to the data.(Don't use np.cov, instead implement it from scratch. standardize the data first)
        
        Args:
            X (numpy.ndarray): Training data of shape (n_samples, n_features)
            
        Returns:
            self: The fitted PCA instance
        """
        #########################################################
        # Standardize the data 
        X_std = self.scaler.fit_transform(X)          
        n_samples = X.shape[0]

        # Compute covariance matrix
        cov_matrix = (X_std.T @ X_std) / (n_samples - 1)   

        # Compute eigenvalues & eigenvectors
        eigen_vals, eigen_vecs = np.linalg.eigh(cov_matrix)

        # Sort eigenvalues & eigenvectors 
        sort_idx = np.argsort(eigen_vals)      
        sort_idx = sort_idx[::-1]             
        eigen_vals = eigen_vals[sort_idx]      
        eigen_vecs = eigen_vecs[:, sort_idx]   

        # Keep only the requested number of components
        if self.n_components is not None:
            if self.n_components < eigen_vecs.shape[1]:
                k = self.n_components
            else:
                k = eigen_vecs.shape[1]
        
            # Select only the top-k eigenvalues and corresponding eigenvectors
            eigen_vals = eigen_vals[:k]
            eigen_vecs = eigen_vecs[:, :k]

        # Results 
        self.components_ = eigen_vecs.T                     
        self.explained_variance_ = eigen_vals               
        self.explained_variance_ratio_ = eigen_vals / eigen_vals.sum()
        self.mean_ = self.scaler.mean_                     
        #########################################################

        return self
    
    def transform(self, X):
        """
        Transform the data using the fitted PCA model. (Don't forget to standardize the data before transforming)
        
        Args:
            X (numpy.ndarray): Data to transform of shape (n_samples, n_features)
            
        Returns:
            numpy.ndarray: Transformed data of shape (n_samples, n_components)
        """
        if self.components_ is None:
            raise ValueError("PCA has not been fitted yet. Call fit() first.")
            
        #########################################################
        # Standardize incoming data
        X_std = self.scaler.transform(X)                     

        # Project onto principal components
        X_transformed = X_std @ self.components_.T    
        
        #########################################################

        return X_transformed

        
    
    def inverse_transform(self, X_transformed):
        """
        Transform data back to its original space.
        
        Args:
            X_transformed (numpy.ndarray): Transformed data of shape (n_samples, n_components)
            
        Returns:
            numpy.ndarray: Data in original space of shape (n_samples, n_features)
        """
        if self.components_ is None:
            raise ValueError("PCA has not been fitted yet. Call fit() first.")
            
        #########################################################
        # Reconstruct the standardized feature space
        X_std_recon = X_transformed @ self.components_      

        # Undo standardization
        X_recon = (X_std_recon * self.scaler.scale_) + self.mean_
        #########################################################

        return X_recon
    
    def get_explained_variance_ratio(self):
        """
        Get the explained variance ratio for each component.
        
        Returns:
            numpy.ndarray: Explained variance ratio for each component
        """
        if self.explained_variance_ratio_ is None:
            raise ValueError("PCA has not been fitted yet. Call fit() first.")
        return self.explained_variance_ratio_
