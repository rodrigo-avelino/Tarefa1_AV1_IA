import numpy as np

class RandomSubsamplingValidation:
    def __init__(self, R=500, test_size=0.20):
        self.R = R
        self.test_size = test_size
        
    def _calcula_mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred)**2)
        
    def _calcula_r2(self, y_true, y_pred):
        ss_res = np.sum((y_true - y_pred)**2)
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        
        if ss_tot == 0:
            return 0.0
        return 1 - (ss_res / ss_tot)
        
    def avaliar_modelo(self, modelo, X, y):
        N = X.shape[0]
        split_idx = int(N * (1 - self.test_size)) # 80% treino / 20% teste
        
        mse_list = []
        r2_list = []
        
        for i in range(self.R):
            # Embaralha os índices
            indices = np.random.permutation(N)
            idx_train = indices[:split_idx]
            idx_test = indices[split_idx:]
            
            # Particiona os dados
            X_train, X_test = X[idx_train], X[idx_test]
            y_train, y_test = y[idx_train], y[idx_test]
            
            # Treina e Prediz
            modelo.fit(X_train, y_train)
            y_pred = modelo.predict(X_test)
            
            # Guarda as métricas da rodada
            mse_list.append(self._calcula_mse(y_test, y_pred))
            r2_list.append(self._calcula_r2(y_test, y_pred))
            
        return mse_list, r2_list