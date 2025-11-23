import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

def generate_heteroscedastic_time_series(n_obs=500):
    """
    Generate synthetic time series with clear trends, seasonality, 
    and significant volatility clustering (heteroscedasticity).
    """
    t = np.arange(n_obs)
    
    # Trend component
    trend = 0.05 * t + 10
    
    # Seasonal component (annual cycle with 52 periods)
    seasonal = 5 * np.sin(2 * np.pi * t / 52) + 3 * np.cos(4 * np.pi * t / 52)
    
    # Volatility clustering using GARCH-like process
    omega, alpha, beta = 0.1, 0.15, 0.75
    sigma2 = np.zeros(n_obs)
    sigma2[0] = omega / (1 - alpha - beta)
    epsilon = np.zeros(n_obs)
    
    for i in range(1, n_obs):
        sigma2[i] = omega + alpha * epsilon[i-1]**2 + beta * sigma2[i-1]
        epsilon[i] = np.sqrt(sigma2[i]) * np.random.standard_t(df=5)
    
    # Combine components
    y = trend + seasonal + epsilon
    
    # Create DataFrame
    dates = pd.date_range(start='2020-01-01', periods=n_obs, freq='W')
    df = pd.DataFrame({
        'date': dates,
        'value': y,
        'volatility': np.sqrt(sigma2)
    })
    
    return df

if __name__ == "__main__":
    # Generate data
    df = generate_heteroscedastic_time_series(n_obs=500)
    
    # Save to CSV
    df.to_csv('time_series_data.csv', index=False)
    
    print(f"Generated time series with {len(df)} observations")
    print(f"\nData statistics:")
    print(df['value'].describe())
    print(f"\nData saved to 'time_series_data.csv'")
