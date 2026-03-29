import numpy as np

class ModeloMedia:
    """
    Modelo base que apenas prevê a média da variável dependente (y_train).
    """
    def __init__(self):
        self.mean_y = None
        
    def fit(self, X, y):
        # Calcula e armazena a média de y
        self.mean_y = np.mean(y)
        
    def predict(self, X):
        # Retorna um vetor onde todas as predições são a média calculada
        N = X.shape[0]
        return np.full((N, 1), self.mean_y)

class MQOTradicional:
    """
    Modelo de Mínimos Quadrados Ordinários (MQO) Tradicional.
    """
    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.beta_hat = None
        
    def _add_intercept(self, X):
        if self.fit_intercept:
            N = X.shape[0]
            # Adiciona uma coluna de 1s para o intercepto
            return np.hstack((np.ones((N, 1)), X))
        return X

    def fit(self, X, y):
        X_ext = self._add_intercept(X)
        # Beta = (X^T * X)^(-1) * X^T * y
        self.beta_hat = np.linalg.inv(X_ext.T @ X_ext) @ X_ext.T @ y
        
    def predict(self, X):
        X_ext = self._add_intercept(X)
        return X_ext @ self.beta_hat

class MQORegularizado:
    """
    Modelo de Mínimos Quadrados Ordinários Regularizado (Tikhonov / Ridge).
    """
    def __init__(self, lambda_val, fit_intercept=True):
        self.lambda_val = lambda_val
        self.fit_intercept = fit_intercept
        self.beta_hat = None
        
    def _add_intercept(self, X):
        if self.fit_intercept:
            N = X.shape[0]
            return np.hstack((np.ones((N, 1)), X))
        return X

    def fit(self, X, y):
        X_ext = self._add_intercept(X)
        p_ext = X_ext.shape[1]
        
        # Cria a matriz Identidade para a regularização
        I = np.eye(p_ext)
        if self.fit_intercept:
            # Pela literatura, não se regulariza o termo de intercepto (beta_0),
            # então zeramos o primeiro elemento da diagonal da matriz identidade.
            I[0, 0] = 0
            
        # Beta = (X^T * X + lambda * I)^(-1) * X^T * y
        self.beta_hat = np.linalg.inv(X_ext.T @ X_ext + self.lambda_val * I) @ X_ext.T @ y
        
    def predict(self, X):
        X_ext = self._add_intercept(X)
        return X_ext @ self.beta_hat