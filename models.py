import numpy as np
from scipy.optimize import minimize
from scipy import stats

class ARMA_Model:
    """Standard ARMA(1,1) model for baseline comparison."""
    
    def __init__(self):
        self.params = None
        self.fitted_values = None
        self.residuals = None
        
    def fit(self, y):
        """Fit ARMA(1,1) model using MLE."""
        
        def neg_log_likelihood(params):
            mu, phi, theta, sigma = params
            n = len(y)
            errors = np.zeros(n)
            errors[0] = y[0] - mu
            
            for t in range(1, n):
                errors[t] = y[t] - mu - phi * (y[t-1] - mu) - theta * errors[t-1]
            
            return 0.5 * n * np.log(2 * np.pi * sigma**2) + np.sum(errors**2) / (2 * sigma**2)
        
        # Initial parameter guess
        x0 = [np.mean(y), 0.5, 0.5, np.std(y)]
        bounds = [(None, None), (-0.99, 0.99), (-0.99, 0.99), (0.01, None)]
        
        result = minimize(neg_log_likelihood, x0, bounds=bounds, method='L-BFGS-B')
        self.params = result.x
        
        # Calculate fitted values and residuals
        mu, phi, theta, sigma = self.params
        errors = np.zeros(len(y))
        fitted = np.zeros(len(y))
        errors[0] = y[0] - mu
        fitted[0] = mu
        
        for t in range(1, len(y)):
            fitted[t] = mu + phi * (y[t-1] - mu) + theta * errors[t-1]
            errors[t] = y[t] - fitted[t]
        
        self.fitted_values = fitted
        self.residuals = errors
        
        return self
    
    def predict(self, n_ahead=1, y_history=None):
        """Generate multi-step ahead forecasts."""
        if self.params is None:
            raise ValueError("Model must be fitted first")
        
        mu, phi, theta, sigma = self.params
        forecasts = np.zeros(n_ahead)
        
        # Use last observation and residual
        last_y = y_history[-1] if y_history is not None else mu
        last_error = 0
        
        for h in range(n_ahead):
            if h == 0:
                forecasts[h] = mu + phi * (last_y - mu) + theta * last_error
            else:
                forecasts[h] = mu + phi * (forecasts[h-1] - mu)
        
        return forecasts


class EGARCH_Model:
    """
    Exponential GARCH model for handling heteroscedasticity.
    Models log(variance) to ensure positive variance.
    """
    
    def __init__(self):
        self.params = None
        self.conditional_volatility = None
        self.residuals = None
        
    def fit(self, y):
        """Fit EGARCH(1,1) model."""
        
        # Demean the series
        y_demean = y - np.mean(y)
        
        def neg_log_likelihood(params):
            omega, alpha, gamma, beta = params
            n = len(y_demean)
            
            log_sigma2 = np.zeros(n)
            log_sigma2[0] = np.log(np.var(y_demean))
            
            ll = 0
            for t in range(1, n):
                z = y_demean[t-1] / np.sqrt(np.exp(log_sigma2[t-1]))
                log_sigma2[t] = (omega + 
                                alpha * (np.abs(z) - np.sqrt(2/np.pi)) + 
                                gamma * z + 
                                beta * log_sigma2[t-1])
                
                ll += -0.5 * (np.log(2 * np.pi) + log_sigma2[t] + 
                             y_demean[t]**2 / np.exp(log_sigma2[t]))
            
            return -ll
        
        # Initial parameters
        x0 = [0.01, 0.1, -0.05, 0.85]
        bounds = [(None, None), (0, 1), (-1, 1), (0, 0.99)]
        
        result = minimize(neg_log_likelihood, x0, bounds=bounds, method='L-BFGS-B')
        self.params = result.x
        
        # Calculate conditional volatility
        omega, alpha, gamma, beta = self.params
        log_sigma2 = np.zeros(len(y_demean))
        log_sigma2[0] = np.log(np.var(y_demean))
        
        for t in range(1, len(y_demean)):
            z = y_demean[t-1] / np.sqrt(np.exp(log_sigma2[t-1]))
            log_sigma2[t] = (omega + 
                            alpha * (np.abs(z) - np.sqrt(2/np.pi)) + 
                            gamma * z + 
                            beta * log_sigma2[t-1])
        
        self.conditional_volatility = np.sqrt(np.exp(log_sigma2))
        self.residuals = y_demean / self.conditional_volatility
        
        return self
    
    def predict_volatility(self, n_ahead=1):
        """Forecast conditional volatility."""
        if self.params is None:
            raise ValueError("Model must be fitted first")
        
        omega, alpha, gamma, beta = self.params
        log_sigma2_forecast = np.zeros(n_ahead)
        
        # Start from last fitted volatility
        log_sigma2_last = np.log(self.conditional_volatility[-1]**2)
        
        for h in range(n_ahead):
            if h == 0:
                log_sigma2_forecast[h] = omega + beta * log_sigma2_last
            else:
                log_sigma2_forecast[h] = omega + beta * log_sigma2_forecast[h-1]
        
        return np.sqrt(np.exp(log_sigma2_forecast))


class GJR_GARCH_Model:
    """
    Glosten-Jagannathan-Runkle GARCH model.
    Allows asymmetric response to positive/negative shocks.
    """
    
    def __init__(self):
        self.params = None
        self.conditional_volatility = None
        self.residuals = None
        
    def fit(self, y):
        """Fit GJR-GARCH(1,1) model."""
        
        y_demean = y - np.mean(y)
        
        def neg_log_likelihood(params):
            omega, alpha, gamma, beta = params
            n = len(y_demean)
            
            sigma2 = np.zeros(n)
            sigma2[0] = np.var(y_demean)
            
            ll = 0
            for t in range(1, n):
                indicator = 1 if y_demean[t-1] < 0 else 0
                sigma2[t] = (omega + 
                            alpha * y_demean[t-1]**2 + 
                            gamma * indicator * y_demean[t-1]**2 + 
                            beta * sigma2[t-1])
                
                if sigma2[t] <= 0:
                    return 1e10
                
                ll += -0.5 * (np.log(2 * np.pi) + np.log(sigma2[t]) + 
                             y_demean[t]**2 / sigma2[t])
            
            return -ll
        
        x0 = [0.05, 0.05, 0.08, 0.85]
        bounds = [(1e-6, None), (0, 1), (0, 1), (0, 0.99)]
        
        result = minimize(neg_log_likelihood, x0, bounds=bounds, method='L-BFGS-B')
        self.params = result.x
        
        # Calculate conditional volatility
        omega, alpha, gamma, beta = self.params
        sigma2 = np.zeros(len(y_demean))
        sigma2[0] = np.var(y_demean)
        
        for t in range(1, len(y_demean)):
            indicator = 1 if y_demean[t-1] < 0 else 0
            sigma2[t] = (omega + 
                        alpha * y_demean[t-1]**2 + 
                        gamma * indicator * y_demean[t-1]**2 + 
                        beta * sigma2[t-1])
        
        self.conditional_volatility = np.sqrt(sigma2)
        self.residuals = y_demean / self.conditional_volatility
        
        return self
    
    def predict_volatility(self, n_ahead=1):
        """Forecast conditional volatility."""
        if self.params is None:
            raise ValueError("Model must be fitted first")
        
        omega, alpha, gamma, beta = self.params
        sigma2_forecast = np.zeros(n_ahead)
        
        sigma2_last = self.conditional_volatility[-1]**2
        
        for h in range(n_ahead):
            if h == 0:
                sigma2_forecast[h] = omega + (alpha + 0.5 * gamma) * sigma2_last + beta * sigma2_last
            else:
                sigma2_forecast[h] = omega + (alpha + 0.5 * gamma) * sigma2_forecast[h-1] + beta * sigma2_forecast[h-1]
        
        return np.sqrt(sigma2_forecast)
