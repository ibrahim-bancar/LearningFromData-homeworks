import numpy as np


class MinMaxScaler():
    def __init__(self, min_limit=0, max_limit=1):
        self.min_limit = min_limit
        self.max_limit = max_limit
        self.data_min = None
        self.data_max = None

    def fit(self, x):
        # Compute the column-wise minimum and maximum values of the dataset
        self.data_min = x.min(axis = 0)
        self.data_max = np.max(x, axis=0)
        return self



    def transform(self, x):
        # Fit the scaler to the data, then transform it
        scaled = (x - self.data_min) / (self.data_max - self.data_min)
        normalized = scaled * (self.max_limit - self.min_limit) + self.min_limit
        return normalized


        

    def fit_transform(self, x):
        # Apply min-max normalization to scale data into the specified range
        self.fit(x)
        return self.transform(x)


    
    def inverse_transform(self, x_scaled):
        # Reverse the min-max scaling to return data to its original scale
        unscaled = (x_scaled - self.min_limit) / (self.max_limit - self.min_limit)
        original = unscaled * (self.data_max - self.data_min) + self.data_min
        return original

       

class TrainTestSplit():
    def __init__(self, tt_ratio=0.5, shuffle=True):
        self.tt_ratio = tt_ratio
        self.shuffle = shuffle

    def shuffler(self, x, y):
        # Randomly shuffle the samples in x and y while preserving correspondence
        indices = np.arange(x.shape[0])
        np.random.shuffle(indices)
        x_shuffled = x[indices]
        y_shuffled = y[indices]
        return x_shuffled, y_shuffled

        
    
    def split(self, x, y):
       # shuffle and then split data into training and testing subsets
        if self.shuffle:
            x, y = self.shuffler(x, y)
    
        n_train = int(self.tt_ratio * x.shape[0])
        # Split data into train/test parts
        x_train = x[:n_train]
        y_train = y[:n_train]
        x_test = x[n_train:]
        y_test = y[n_train:]

        return x_train, x_test, y_train, y_test



    
    def __call__(self, x, y):
        return self.split(x, y)


        
