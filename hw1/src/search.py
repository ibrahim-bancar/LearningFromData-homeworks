import numpy as np


class RandomizedSearchCV:
    def __init__(self, estimators, param_distributions_dict, n_iter=10, scoring=None, cv=5, random_state=None, scaler=None):
        # Save all the setup stuff: which models, params, how many tries, etc.
        self.estimators = estimators
        self.param_distributions_dict = param_distributions_dict
        self.n_iter = n_iter
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state
        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None
        self.scaler = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        # Start with worst possible score so any real result will be better
        best_score = np.inf
        best_params = None
        best_estimator = None
        # Start with worst possible score so any real result will be better
        for name, EstimatorClass in self.estimators.items():
            param_dist = self.param_distributions_dict[name]

            for _ in range(self.n_iter):
                # Grab a random config of parameters for this run
                params = {k: np.random.choice(v) for k, v in param_dist.items()}
                estimator = EstimatorClass(**params) # Grab a random config of parameters for this run

                fold_size = len(X) // self.cv
                scores = []

                for i in range(self.cv):
                    # figure out which slice of data to use
                    start = i * fold_size
                    end = start + fold_size
                    # create validation fold
                    X_val = X[start:end]
                    y_val = y[start:end]
                    
                    X_train = np.concatenate((X[:start], X[end:]), axis=0)
                    y_train = np.concatenate((y[:start], y[end:]), axis=0)
                    # train and predict
                    estimator.fit(X_train, y_train)
                    y_pred = estimator.predict(X_val)
                    # if user gave a custom scoring function, use it
                    if self.scoring:
                        score = self.scoring(y_val, y_pred)
                    else:
                        score = np.mean((y_val - y_pred) ** 2)  # MSE

                    scores.append(score)
                    
                avg_score = np.mean(scores)
                # If this config worked better than everything else so far, save it
                if avg_score < best_score:
                    best_score = avg_score
                    best_params = params
                    best_estimator = EstimatorClass(**params)
        # train the best one on the full data
        best_estimator.fit(X, y)

        self.best_score_ = best_score
        self.best_params_ = best_params
        self.best_estimator_ = best_estimator
        
    
    def _k_fold_split(self, n_samples, n_splits):
         # manually doing k-fold splitting without sklearn
        indices = np.arange(n_samples)
        fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
        fold_sizes[:n_samples % n_splits] += 1  # if data doesn't divide evenly, distribute leftovers

        current = 0
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            test_indices = indices[start:stop]
            train_indices = np.concatenate([indices[:start], indices[stop:]])
            yield train_indices, test_indices
            current = stop

    def _score(self, y_true, y_pred):
        # use user-defined scoring if provided, otherwise default to MSE
        if self.scoring is not None:
            return self.scoring(y_true, y_pred)
        else:
            return np.mean((y_true - y_pred) ** 2) 
        
