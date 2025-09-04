import numpy as np
from typing import List, Tuple, Optional, Union

class MLP:
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        output_size: int,
        activation: str = 'relu',
        output_activation: str = 'softmax',
        learning_rate: float = 0.01
    ):
        """
        Initialize Multi-Layer Perceptron
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of sizes for hidden layers
            output_size: Number of output classes
            activation: Activation function for hidden layers ('relu' or 'sigmoid')
            output_activation: Activation function for output layer ('softmax' or 'sigmoid')
            learning_rate: Learning rate for gradient descent
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.activation = activation
        self.output_activation = output_activation
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
         
        # Define full layer sizes: input → hidden(s) → output
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # Use He initialization for ReLU, Xavier for Sigmoid/other activations
            if self.activation == 'relu':
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            
            # Initialize weights with scaled random normal values
            self.weights.append(np.random.randn(fan_in, fan_out) * scale)
            
            # Initialize biases as zeros
            self.biases.append(np.zeros((1, fan_out)))
        
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function"""
        #########################################################
        return 1 / (1 + np.exp(-x))
        #########################################################

        
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation function"""
        #########################################################
        return np.maximum(x,0)
        #########################################################

    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax activation function"""
        #########################################################
        exp_shifted = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
        #########################################################


    
    def _activation_derivative(self, x: np.ndarray, activation: str) -> np.ndarray:
        """Compute derivative of activation function"""
        if activation == 'sigmoid':
            #########################################################
            f = self._sigmoid(x)
            return f*(1-f)
            #########################################################

            
        elif activation == 'relu':
            #########################################################
            derivative = np.zeros_like(x)
            derivative[x > 0] = 1.0
            return derivative
            #########################################################

            
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
    
    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Forward pass through the network
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Tuple of (activations, pre_activations) for all layers
        """
        activations = [X]
        pre_activations = []
        
        #########################################################
        a = X # Initialize current activation with the input data
        num_layers = len(self.weights)
        # Iterate through each layer for forward propagation
        for i in range(num_layers):
            # Pre-activation: linear combination z = aW + b
            z = a @ self.weights[i] + self.biases[i]
            pre_activations.append(z)

            if i == num_layers-1: # Check if this is the final layer
                if self.output_activation == 'softmax':
                    a = self._softmax(z)
                elif self.output_activation == 'sigmoid':
                    a = self._sigmoid(z)
                else:
                    raise ValueError(f"Unsupported output activation: {self.output_activation}")
            else:
                 # Hidden layer: apply chosen activation
                if self.activation == 'relu':
                    a = self._relu(z)
                elif self.activation == 'sigmoid':
                    a = self._sigmoid(z)
                else:
                    raise ValueError(f"Unsupported activation: {self.activation}")
            activations.append(a)
        #########################################################
        return activations, pre_activations
    
    def backward(
        self,
        X: np.ndarray,
        y: np.ndarray,
        activations: List[np.ndarray],
        pre_activations: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backward pass to compute gradients
        
        Args:
            X: Input data
            y: True labels
            activations: List of activations from forward pass
            pre_activations: List of pre-activations from forward pass
            
        Returns:
            Tuple of (weight_gradients, bias_gradients)
        """
        #########################################################
        # Initialize gradient lists for weights and biases
        weight_grads = []
        bias_grads = []
        
        num_layers = len(self.weights)
        
        delta = activations[-1] - y  # Compute initial error at output: delta = output_activation - true_label

        # Backpropagate through layers in reverse order
        for i in reversed(range(num_layers)):     
            a_prev = activations[i]         
            z = pre_activations[i] 
            
            # Compute gradients w.r.t. weights and biases
            dw = a_prev.T @ delta / X.shape[0]
            db = np.sum(delta, axis=0, keepdims=True) / X.shape[0]
            
            # Insert gradients at the beginning to maintain correct order
            weight_grads.insert(0,dw)  
            bias_grads.insert(0,db)

            # If not the first layer, compute delta for previous layer
            if i > 0:  
                 da = delta @ self.weights[i].T  
                 dz = da * self._activation_derivative(pre_activations[i - 1], self.activation)
                 delta = dz  
        return weight_grads, bias_grads
        #########################################################

    

    
    def update_parameters(
        self,
        weight_gradients: List[np.ndarray],
        bias_gradients: List[np.ndarray]
    ) -> None:
        """Update network parameters using computed gradients"""
        #########################################################
        # Iterate through each layer's parameters
        for i in range(len(self.weights)):
             # Gradient descent update for weights
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
        #########################################################

        
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: Optional[int] = None,
        verbose: bool = True
    ) -> List[float]:
        """
        Train the MLP
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training epochs
            batch_size: Size of mini-batches (None for full batch)
            verbose: Whether to print training progress
            
        Returns:
            List of training losses
        """
        #########################################################
        n_samples = X.shape[0]
        losses: List[float] = []

        for epoch in range(epochs):
            # Shuffle once per epoch 
            perm = np.random.permutation(n_samples)
            X_shuf, y_shuf = X[perm], y[perm]

            epoch_loss, n_batches = 0.0, 0

            # Iterate over all mini-batches
            step = batch_size or n_samples
            for start in range(0, n_samples, step):
                end = start + step
                X_batch, y_batch = X_shuf[start:end], y_shuf[start:end]

                # Forward pass
                activations, pre_acts = self.forward(X_batch)
                y_pred = np.clip(activations[-1], 1e-8, 1 - 1e-8)

                # Compute Loss
                if self.output_size == 1:                
                    loss = -np.mean(y_batch * np.log(y_pred) +
                                    (1 - y_batch) * np.log(1 - y_pred))
                else:                                   
                    loss = -np.mean(np.sum(y_batch * np.log(y_pred), axis=1))

                # backward pass and parameter update
                dW, dB = self.backward(X_batch, y_batch, activations, pre_acts)
                self.update_parameters(dW, dB)

                epoch_loss += loss
                n_batches  += 1
                
            # Store average loss for the epoch
            losses.append(epoch_loss / n_batches)

            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1:3d}/{epochs} — loss: {losses[-1]:.4f}")

        return losses
        #########################################################



    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for input data
        
        Args:
            X: Input data
            
        Returns:
            Predicted class labels
        """
        #########################################################
        # Perform forward pass to obtain output activations
        activations, _ = self.forward(X)
        y_pred = activations[-1]
    
        if self.output_activation == 'sigmoid':
            # Binary classification
            return (y_pred > 0.5).astype(int)
    
        elif self.output_activation == 'softmax':
            # Multi-class classification
            return np.argmax(y_pred, axis=1)
    
        else:
            raise ValueError(f"Unsupported output activation: {self.output_activation}")
        #########################################################

       
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions for input data
        
        Args:
            X: Input data
            
        Returns:
            Predicted probabilities
        """
        #########################################################
        # Forward pass to compute output layer activations
        activations, _ = self.forward(X)
        return activations[-1]
        #########################################################

        