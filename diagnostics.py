import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

class ModelDiagnostics:
    """Comprehensive diagnostic testing for time series models."""
    
    def __init__(self, residuals, name="Model"):
        self.residuals = residuals
        self.name = name
        self.results = {}
        
    def ljung_box_test(self, lags=20):
        """
        Ljung-Box test for autocorrelation in residuals.
        H0: No autocorrelation up to lag h
        """
        n = len(self.residuals)
        acf_vals = self._compute_acf(lags)
        
        Q = n * (n + 2) * np.sum(acf_vals[1:]**2 / (n - np.arange(1, lags + 1)))
        p_value = 1 - stats.chi2.cdf(Q, lags)
        
        self.results['ljung_box'] = {
            'statistic': Q,
            'p_value': p_value,
            'lags': lags,
            'reject_h0': p_value < 0.05
        }
        
        return Q, p_value
    
    def ljung_box_squared_test(self, lags=20):
        """
        Ljung-Box test on squared residuals for ARCH effects.
        Tests for remaining heteroscedasticity.
        """
        squared_resid = self.residuals**2
        n = len(squared_resid)
        acf_vals = self._compute_acf_squared(lags)
        
        Q = n * (n + 2) * np.sum(acf_vals[1:]**2 / (n - np.arange(1, lags + 1)))
        p_value = 1 - stats.chi2.cdf(Q, lags)
        
        self.results['ljung_box_squared'] = {
            'statistic': Q,
            'p_value': p_value,
            'lags': lags,
            'reject_h0': p_value < 0.05
        }
        
        return Q, p_value
    
    def jarque_bera_test(self):
        """
        Jarque-Bera test for normality of residuals.
        H0: Residuals are normally distributed
        """
        n = len(self.residuals)
        skewness = stats.skew(self.residuals)
        kurtosis = stats.kurtosis(self.residuals)
        
        JB = (n / 6) * (skewness**2 + (kurtosis**2) / 4)
        p_value = 1 - stats.chi2.cdf(JB, 2)
        
        self.results['jarque_bera'] = {
            'statistic': JB,
            'p_value': p_value,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'reject_h0': p_value < 0.05
        }
        
        return JB, p_value
    
    def normality_test(self):
        """Shapiro-Wilk test for normality."""
        if len(self.residuals) > 5000:
            sample = np.random.choice(self.residuals, 5000, replace=False)
        else:
            sample = self.residuals
            
        statistic, p_value = stats.shapiro(sample)
        
        self.results['shapiro_wilk'] = {
            'statistic': statistic,
            'p_value': p_value,
            'reject_h0': p_value < 0.05
        }
        
        return statistic, p_value
    
    def run_all_tests(self):
        """Execute all diagnostic tests."""
        print(f"\n{'='*60}")
        print(f"Diagnostic Tests for {self.name}")
        print(f"{'='*60}\n")
        
        # Ljung-Box test on residuals
        Q, p = self.ljung_box_test()
        print(f"Ljung-Box Test (Residuals):")
        print(f"  Q-statistic: {Q:.4f}")
        print(f"  P-value: {p:.4f}")
        print(f"  Result: {'REJECT H0 - Autocorrelation present' if p < 0.05 else 'FAIL TO REJECT H0 - No significant autocorrelation'}\n")
        
        # Ljung-Box test on squared residuals
        Q_sq, p_sq = self.ljung_box_squared_test()
        print(f"Ljung-Box Test (Squared Residuals - ARCH Effects):")
        print(f"  Q-statistic: {Q_sq:.4f}")
        print(f"  P-value: {p_sq:.4f}")
        print(f"  Result: {'REJECT H0 - ARCH effects present' if p_sq < 0.05 else 'FAIL TO REJECT H0 - No significant ARCH effects'}\n")
        
        # Jarque-Bera test
        JB, p_jb = self.jarque_bera_test()
        print(f"Jarque-Bera Test (Normality):")
        print(f"  JB-statistic: {JB:.4f}")
        print(f"  P-value: {p_jb:.4f}")
        print(f"  Skewness: {self.results['jarque_bera']['skewness']:.4f}")
        print(f"  Kurtosis: {self.results['jarque_bera']['kurtosis']:.4f}")
        print(f"  Result: {'REJECT H0 - Non-normal residuals' if p_jb < 0.05 else 'FAIL TO REJECT H0 - Residuals are normal'}\n")
        
        # Shapiro-Wilk test
        SW, p_sw = self.normality_test()
        print(f"Shapiro-Wilk Test (Normality):")
        print(f"  W-statistic: {SW:.4f}")
        print(f"  P-value: {p_sw:.4f}")
        print(f"  Result: {'REJECT H0 - Non-normal residuals' if p_sw < 0.05 else 'FAIL TO REJECT H0 - Residuals are normal'}\n")
        
        return self.results
    
    def plot_diagnostics(self, save_path=None):
        """Generate diagnostic plots."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residuals plot
        axes[0, 0].plot(self.residuals)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[0, 0].set_title('Standardized Residuals')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Histogram with normal overlay
        axes[0, 1].hist(self.residuals, bins=50, density=True, alpha=0.7, edgecolor='black')
        x = np.linspace(self.residuals.min(), self.residuals.max(), 100)
        axes[0, 1].plot(x, stats.norm.pdf(x, 0, 1), 'r-', lw=2, label='Normal(0,1)')
        axes[0, 1].set_title('Histogram of Residuals')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        stats.probplot(self.residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # ACF of squared residuals
        lags = min(40, len(self.residuals) // 4)
        acf_squared = self._compute_acf_squared(lags)
        
        axes[1, 1].bar(range(lags + 1), acf_squared, width=0.3, alpha=0.7)
        
        # Confidence intervals
        conf_int = 1.96 / np.sqrt(len(self.residuals))
        axes[1, 1].axhline(y=conf_int, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].axhline(y=-conf_int, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('ACF of Squared Residuals')
        axes[1, 1].set_xlabel('Lag')
        axes[1, 1].set_ylabel('ACF')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _compute_acf(self, lags):
        """Compute autocorrelation function."""
        acf_vals = np.zeros(lags + 1)
        mean_resid = np.mean(self.residuals)
        c0 = np.sum((self.residuals - mean_resid)**2) / len(self.residuals)
        
        for k in range(lags + 1):
            if k == 0:
                acf_vals[k] = 1.0
            else:
                ck = np.sum((self.residuals[:-k] - mean_resid) * 
                           (self.residuals[k:] - mean_resid)) / len(self.residuals)
                acf_vals[k] = ck / c0
                
        return acf_vals
    
    def _compute_acf_squared(self, lags):
        """Compute ACF of squared residuals."""
        squared = self.residuals**2
        acf_vals = np.zeros(lags + 1)
        mean_sq = np.mean(squared)
        c0 = np.sum((squared - mean_sq)**2) / len(squared)
        
        for k in range(lags + 1):
            if k == 0:
                acf_vals[k] = 1.0
            else:
                ck = np.sum((squared[:-k] - mean_sq) * 
                           (squared[k:] - mean_sq)) / len(squared)
                acf_vals[k] = ck / c0
                
        return acf_vals


def detect_volatility_clustering(series, window=20):
    """
    Visual detection of volatility clustering using rolling standard deviation.
    """
    rolling_std = pd.Series(series).rolling(window=window).std()
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    axes[0].plot(series)
    axes[0].set_title('Time Series')
    axes[0].set_ylabel('Value')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(rolling_std)
    axes[1].set_title(f'Rolling Standard Deviation (window={window})')
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Std Dev')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
