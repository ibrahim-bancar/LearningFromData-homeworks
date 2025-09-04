import numpy as np
from scipy.stats import mode
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
from typing import Any


def calculate_psnr(pred: np.ndarray, true: np.ndarray, eps: float = 1e-4) -> float:
    """
    Calculate the Peak Signal-to-Noise Ratio (PSNR) between two images.

    PSNR is a metric used to measure the quality of reconstruction of an image.
    It is calculated as the ratio between the maximum possible power of a signal 
    and the power of corrupting noise that affects the fidelity of its representation.

    Args:
        pred (np.ndarray): The predicted image or reconstructed image as a NumPy array.
        true (np.ndarray): The ground truth image as a NumPy array.
        eps (float, optional): A small constant added to avoid division by zero. Default is 1e-4.

    Returns:
        float: The PSNR value in decibels (dB).
    """
    #########################################################
    # Ensure both inputs are float arrays to avoid overflow issues
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)

    # Mean-Squared Error 
    mse = np.mean((pred - true) ** 2)

    # If the images are identical (MSE → 0), PSNR is infinite
    if mse < eps:
        mse = eps

    # Dynamic range of the signal
    data_range = np.max(true) - np.min(true)
    if data_range == 0:               
        data_range = np.max(pred) - np.min(pred)
    if data_range == 0:             
        data_range = 1.0

    # PSNR in decibels
    psnr = 10 * np.log10((data_range ** 2) / mse)
    return float(psnr)
    #########################################################

    

def map_clusters_to_labels_2d(pred_2d: np.ndarray, true_2d: np.ndarray, k: int) -> np.ndarray:
    """    
    Maps predicted cluster labels in a 2D array to true labels based on 
    the mode of true labels within each cluster.

    Args:
        pred_2d (np.ndarray): 2D array of predicted cluster labels.
        true_2d (np.ndarray): 2D array of ground truth labels.
        k (int): Number of clusters.

    Returns:
        np.ndarray: 2D array where each predicted cluster label is replaced by 
                    the most frequent true label in that cluster.
    """
    # Flatten the 2D arrays to 1D for easier indexing
    pred_flat = pred_2d.flatten()
    true_flat = true_2d.flatten().astype(int)
    mapping = {}

    #########################################################
    # Build a mapping from each cluster label to the most frequent
    # ground truth label (mode) among the pixels assigned to that cluster
    for cluster_label in range(k):
        mask = pred_flat == cluster_label
        if np.any(mask):  # If the cluster exists in the predictions
            most_common = mode(true_flat[mask], keepdims=False)
            mapping[cluster_label] = int(most_common.mode)
        else:
            # Fallback: keep original cluster label if no matching pixels
            mapping[cluster_label] = cluster_label

    # Apply mapping using vectorization for efficiency
    mapper = np.vectorize(lambda x: mapping.get(x, x))
    mapped_flat = mapper(pred_flat)
    #########################################################
    
    # Reshape to original 2D shape and return
    return mapped_flat.reshape(pred_2d.shape)

def clustering_accuracy(true_labels, pred_labels):
    """
    Calculate the clustering accuracy by finding the optimal assignment 
    between true labels and predicted labels using the Hungarian algorithm.

    Parameters:
    -----------
    true_labels : numpy.ndarray
        Array of true labels for the data points. Must be a 1D array or 
        flattenable to 1D.
    pred_labels : numpy.ndarray
        Array of predicted labels for the data points. Must be a 1D array or 
        flattenable to 1D.

    Returns:
    --------
    float
        The clustering accuracy, computed as the sum of the optimal assignment 
        values divided by the total sum of the confusion matrix.

    Notes:
    ------
    - This function uses the confusion matrix to compute the accuracy and 
      applies the Hungarian algorithm (linear sum assignment) to find the 
      optimal mapping between clusters and true labels.
    - The confusion matrix is adjusted to exclude the first row and column 
      before performing the assignment.

    Example:
    --------
    >>> from sklearn.metrics import confusion_matrix
    >>> true_labels = np.array([0, 1, 1, 0])
    >>> pred_labels = np.array([1, 0, 0, 1])
    >>> clustering_accuracy(true_labels, pred_labels)
    0.5
    """
    #########################################################
    # Make sure the labels are 1D arrays
    true_flat = np.array(true_labels).flatten()
    pred_flat = np.array(pred_labels).flatten()

    # Check if both arrays have same length
    assert len(true_flat) == len(pred_flat), "Label lengths must match."

    # Create confusion matrix (rows = true, columns = predicted)
    cm = confusion_matrix(true_flat, pred_flat)

    # Get number of rows and columns in confusion matrix
    rows, cols = cm.shape

    # If not square, make it square by adding zeros
    if rows != cols:
        size = max(rows, cols)
        new_cm = np.zeros((size, size), dtype=int)
        new_cm[:rows, :cols] = cm
        cm = new_cm

    # Use Hungarian algorithm to find best label matching
    row_ind, col_ind = linear_sum_assignment(-cm)  # We want max not min, so use negative

    # Count the total correct matches
    correct = cm[row_ind, col_ind].sum()

    # Calculate accuracy by dividing by total number of samples
    total = cm.sum()
    if total == 0:
        return 0.0

    acc = correct / total
    
    #########################################################
    return float(acc)