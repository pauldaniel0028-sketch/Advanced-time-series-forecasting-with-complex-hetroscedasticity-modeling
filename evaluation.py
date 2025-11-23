import numpy as np
from scipy import stats

class ForecastEvaluator:
    """
    Comprehensive forecast evaluation with metrics that penalize 
    volatility misestimation and assess prediction interval coverage.
    """
    
    def __init__(self, actuals, forecasts, volatility_forecasts=None):
        self.actuals = np.array(actuals)
        self.forecasts = np.array(forecasts)
        self.volatility_forecasts = volatility_forecasts
        self.errors = self.actuals - self.forecasts
        
    def mse(self):
        """Mean Squared Error."""
        return np.mean(self.errors**2)
    
    def mae(self):
        """Mean Absolute Error."""
        return np.mean(np.abs(self.errors))
    
    def rmse(self):
        """Root Mean Squared Error."""
        return np.sqrt(self.mse())
    
    def mape(self):
        """Mean Absolute Percentage Error."""
        non_zero = self.actuals != 0
        return np.mean(np.abs(self.errors[non_zero] / self.actuals[non_zero])) * 100
    
    def penalized_mse(self):
        """
        Penalized MSE that accounts for volatility misestimation.
        Lower values indicate better performance.
        """
        if self.volatility_forecasts is None:
            return self.mse()
        
        # Penalize based on standardized errors
        standardized_errors = self.errors / (self.volatility_forecasts + 1e-8)
        return np.mean(standardized_errors**2)
    
    def value_at_risk_metric(self, alpha=0.05):
        """
        Value at Risk (VaR) metric.
        Evaluates the accuracy of risk forecasts.
        """
        if self.volatility_forecasts is None:
            return None
        
        # Calculate VaR at alpha level
        z_alpha = stats.norm.ppf(alpha)
        var_forecast = self.forecasts + z_alpha * self.volatility_forecasts
        
        # Count violations (actual < VaR)
        violations = np.sum(self.actuals < var_forecast)
        violation_rate = violations / len(self.actuals)
        
        # Expected violation rate is alpha
        return {
            'var_forecast': var_forecast,
            'violations': violations,
            'violation_rate': violation_rate,
            'expected_rate': alpha,
            'acceptable': abs(violation_rate - alpha) < 0.02
        }
    
    def prediction_interval_coverage(self, confidence=0.95):
        """
        Calculate coverage of prediction intervals.
        Ideal coverage should be close to the specified confidence level.
        """
        if self.volatility_forecasts is None:
            return None
        
        alpha = 1 - confidence
        z_score = stats.norm.ppf(1 - alpha/2)
        
        lower_bound = self.forecasts - z_score * self.volatility_forecasts
        upper_bound = self.forecasts + z_score * self.volatility_forecasts
        
        coverage = np.mean((self.actuals >= lower_bound) & (self.actuals <= upper_bound))
        
        return {
            'coverage': coverage,
            'target': confidence,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'width': np.mean(upper_bound - lower_bound)
        }
    
    def diebold_mariano_test(self, competitor_errors):
        """
        Diebold-Mariano test for comparing forecast accuracy.
        H0: Two forecasts have equal accuracy
        """
        d = self.errors**2 - competitor_errors**2
        d_bar = np.mean(d)
        
        # Calculate standard error with HAC correction
        gamma_0 = np.var(d, ddof=1)
        se = np.sqrt(gamma_0 / len(d))
        
        dm_stat = d_bar / se
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        
        return {
            'statistic': dm_stat,
            'p_value': p_value,
            'reject_h0': p_value < 0.05,
            'superior': 'Model 1' if dm_stat < 0 else 'Model 2'
        }
    
    def all_metrics(self):
        """Calculate all available metrics."""
        metrics = {
            'MSE': self.mse(),
            'MAE': self.mae(),
            'RMSE': self.rmse(),
            'MAPE': self.mape()
        }
        
        if self.volatility_forecasts is not None:
            metrics['Penalized_MSE'] = self.penalized_mse()
            
            var_results = self.value_at_risk_metric(alpha=0.05)
            metrics['VaR_Violations'] = var_results['violations']
            metrics['VaR_Violation_Rate'] = var_results['violation_rate']
            
            coverage = self.prediction_interval_coverage(confidence=0.95)
            metrics['PI_Coverage_95'] = coverage['coverage']
            metrics['PI_Width_95'] = coverage['width']
        
        return metrics


def rolling_window_forecast(model, data, train_size, horizon, refit=True):
    """
    Perform rolling window out-of-sample forecasting.
    
    Parameters:
    -----------
    model : Model instance
        Model to use for forecasting
    data : array-like
        Complete time series data
    train_size : int
        Initial training window size
    horizon : int
        Forecast horizon
    refit : bool
        Whether to refit model at each step
    
    Returns:
    --------
    forecasts : array
        Out-of-sample forecasts
    actuals : array
        Actual values
    """
    n = len(data)
    n_forecasts = n - train_size - horizon + 1
    
    forecasts = []
    actuals = []
    
    for i in range(n_forecasts):
        train_end = train_size + i
        test_start = train_end
        test_end = test_start + horizon
        
        if test_end > n:
            break
        
        train_data = data[:train_end]
        test_data = data[test_start:test_end]
        
        # Fit model
        if refit or i == 0:
            model.fit(train_data)
        
        # Generate forecast
        forecast = model.predict(n_ahead=horizon, y_history=train_data)
        
        forecasts.append(forecast)
        actuals.append(test_data)
    
    return np.array(forecasts), np.array(actuals)


def multi_step_evaluation(model, data, train_size, max_horizon=100, step=10):
    """
    Evaluate model at multiple forecast horizons.
    """
    results = []
    
    for h in range(step, max_horizon + 1, step):
        forecasts, actuals = rolling_window_forecast(model, data, train_size, h)
        
        # Flatten for evaluation
        forecasts_flat = forecasts.flatten()
        actuals_flat = actuals.flatten()
        
        evaluator = ForecastEvaluator(actuals_flat, forecasts_flat)
        metrics = evaluator.all_metrics()
        metrics['horizon'] = h
        
        results.append(metrics)
    
    return results
