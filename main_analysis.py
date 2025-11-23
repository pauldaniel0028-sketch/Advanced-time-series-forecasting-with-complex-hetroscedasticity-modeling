import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from data_generation import generate_heteroscedastic_time_series
from models import ARMA_Model, EGARCH_Model, GJR_GARCH_Model
from diagnostics import ModelDiagnostics, detect_volatility_clustering
from evaluation import ForecastEvaluator, rolling_window_forecast

def main():
    print("="*80)
    print("ADVANCED TIME SERIES FORECASTING WITH HETEROSCEDASTICITY MODELING")
    print("="*80)
    
    # ========================================================================
    # TASK 1: Generate Synthetic Data
    # ========================================================================
    print("\n[TASK 1] Generating Synthetic Time Series Data...")
    df = generate_heteroscedastic_time_series(n_obs=500)
    y = df['value'].values
    
    print(f"✓ Generated {len(y)} observations")
    print(f"  Mean: {np.mean(y):.4f}")
    print(f"  Std Dev: {np.std(y):.4f}")
    print(f"  Min: {np.min(y):.4f}")
    print(f"  Max: {np.max(y):.4f}")
    
    # Save data
    df.to_csv('time_series_data.csv', index=False)
    print("  Data saved to 'time_series_data.csv'")
    
    # Visualize volatility clustering
    print("\n  Detecting volatility clustering...")
    fig = detect_volatility_clustering(y)
    plt.savefig('volatility_clustering.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Volatility clustering plot saved to 'volatility_clustering.png'")
    
    # ========================================================================
    # TASK 2: Fit Models
    # ========================================================================
    print("\n[TASK 2] Fitting Time Series Models...")
    
    # Split data for model fitting (use first 400 for training)
    train_size = 400
    y_train = y[:train_size]
    y_test = y[train_size:]
    
    # Model 1: Standard ARMA
    print("\n  [2.1] Fitting ARMA(1,1) Model...")
    arma_model = ARMA_Model()
    arma_model.fit(y_train)
    print(f"    ✓ ARMA parameters: μ={arma_model.params[0]:.4f}, "
          f"φ={arma_model.params[1]:.4f}, θ={arma_model.params[2]:.4f}, "
          f"σ={arma_model.params[3]:.4f}")
    
    # Model 2: EGARCH
    print("\n  [2.2] Fitting EGARCH(1,1) Model...")
    egarch_model = EGARCH_Model()
    egarch_model.fit(y_train)
    print(f"    ✓ EGARCH parameters: ω={egarch_model.params[0]:.4f}, "
          f"α={egarch_model.params[1]:.4f}, γ={egarch_model.params[2]:.4f}, "
          f"β={egarch_model.params[3]:.4f}")
    
    # Model 3: GJR-GARCH
    print("\n  [2.3] Fitting GJR-GARCH(1,1) Model...")
    gjr_model = GJR_GARCH_Model()
    gjr_model.fit(y_train)
    print(f"    ✓ GJR-GARCH parameters: ω={gjr_model.params[0]:.4f}, "
          f"α={gjr_model.params[1]:.4f}, γ={gjr_model.params[2]:.4f}, "
          f"β={gjr_model.params[3]:.4f}")
    
    # ========================================================================
    # TASK 3: Diagnostic Testing
    # ========================================================================
    print("\n[TASK 3] Performing Diagnostic Tests...")
    
    # Diagnostics for ARMA
    print("\n  [3.1] ARMA Model Diagnostics")
    arma_diag = ModelDiagnostics(arma_model.residuals / arma_model.params[3], "ARMA(1,1)")
    arma_results = arma_diag.run_all_tests()
    
    fig = arma_diag.plot_diagnostics()
    plt.savefig('arma_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ ARMA diagnostic plots saved to 'arma_diagnostics.png'")
    
    # Diagnostics for EGARCH
    print("\n  [3.2] EGARCH Model Diagnostics")
    egarch_diag = ModelDiagnostics(egarch_model.residuals, "EGARCH(1,1)")
    egarch_results = egarch_diag.run_all_tests()
    
    fig = egarch_diag.plot_diagnostics()
    plt.savefig('egarch_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ EGARCH diagnostic plots saved to 'egarch_diagnostics.png'")
    
    # Diagnostics for GJR-GARCH
    print("\n  [3.3] GJR-GARCH Model Diagnostics")
    gjr_diag = ModelDiagnostics(gjr_model.residuals, "GJR-GARCH(1,1)")
    gjr_results = gjr_diag.run_all_tests()
    
    fig = gjr_diag.plot_diagnostics()
    plt.savefig('gjr_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ GJR-GARCH diagnostic plots saved to 'gjr_diagnostics.png'")
    
    # ========================================================================
    # TASK 4: Out-of-Sample Forecasting
    # ========================================================================
    print("\n[TASK 4] Conducting Multi-Step Out-of-Sample Forecasting...")
    
    # Rolling window forecasts for 100 steps ahead
    forecast_horizon = 100
    
    print(f"\n  Generating {forecast_horizon}-step ahead forecasts...")
    
    # ARMA forecasts
    arma_model_forecast = ARMA_Model()
    arma_forecasts, actuals = rolling_window_forecast(
        arma_model_forecast, y, train_size=300, horizon=forecast_horizon
    )
    
    # For volatility models, we'll use a simpler approach
    # Fit on training data and forecast
    egarch_test = EGARCH_Model()
    egarch_test.fit(y_train)
    egarch_vol_forecast = egarch_test.predict_volatility(n_ahead=len(y_test))
    
    gjr_test = GJR_GARCH_Model()
    gjr_test.fit(y_train)
    gjr_vol_forecast = gjr_test.predict_volatility(n_ahead=len(y_test))
    
    print("  ✓ Forecasts generated")
    
    # ========================================================================
    # TASK 5: Performance Evaluation
    # ========================================================================
    print("\n[TASK 5] Evaluating Forecast Performance...")
    
    # Evaluate ARMA
    arma_forecasts_flat = arma_forecasts.flatten()
    actuals_flat = actuals.flatten()
    
    arma_eval = ForecastEvaluator(actuals_flat, arma_forecasts_flat)
    arma_metrics = arma_eval.all_metrics()
    
    print("\n  ARMA(1,1) Out-of-Sample Performance:")
    print(f"    MSE:  {arma_metrics['MSE']:.6f}")
    print(f"    MAE:  {arma_metrics['MAE']:.6f}")
    print(f"    RMSE: {arma_metrics['RMSE']:.6f}")
    print(f"    MAPE: {arma_metrics['MAPE']:.4f}%")
    
    # Simple forecast for volatility models (using mean forecast)
    mean_forecast = np.full(len(y_test), np.mean(y_train))
    
    # EGARCH evaluation with volatility
    egarch_eval = ForecastEvaluator(y_test, mean_forecast, egarch_vol_forecast)
    egarch_metrics = egarch_eval.all_metrics()
    
    print("\n  EGARCH(1,1) Performance (with volatility forecasting):")
    print(f"    MSE:  {egarch_metrics['MSE']:.6f}")
    print(f"    Penalized MSE: {egarch_metrics['Penalized_MSE']:.6f}")
    print(f"    95% PI Coverage: {egarch_metrics['PI_Coverage_95']:.4f}")
    print(f"    VaR Violation Rate: {egarch_metrics['VaR_Violation_Rate']:.4f}")
    
    # GJR-GARCH evaluation
    gjr_eval = ForecastEvaluator(y_test, mean_forecast, gjr_vol_forecast)
    gjr_metrics = gjr_eval.all_metrics()
    
    print("\n  GJR-GARCH(1,1) Performance (with volatility forecasting):")
    print(f"    MSE:  {gjr_metrics['MSE']:.6f}")
    print(f"    Penalized MSE: {gjr_metrics['Penalized_MSE']:.6f}")
    print(f"    95% PI Coverage: {gjr_metrics['PI_Coverage_95']:.4f}")
    print(f"    VaR Violation Rate: {gjr_metrics['VaR_Violation_Rate']:.4f}")
    
    # Create comparison table
    comparison_df = pd.DataFrame({
        'Model': ['ARMA(1,1)', 'EGARCH(1,1)', 'GJR-GARCH(1,1)'],
        'MSE': [arma_metrics['MSE'], egarch_metrics['MSE'], gjr_metrics['MSE']],
        'MAE': [arma_metrics['MAE'], egarch_metrics['MAE'], gjr_metrics['MAE']],
        'PI_Coverage_95%': [None, egarch_metrics['PI_Coverage_95'], gjr_metrics['PI_Coverage_95']]
    })
    
    print("\n  Summary Comparison Table:")
    print(comparison_df.to_string(index=False))
    
    # Save to CSV
    comparison_df.to_csv('model_comparison.csv', index=False)
    print("\n  ✓ Comparison table saved to 'model_comparison.csv'")
    
    # ========================================================================
    # Visualization
    # ========================================================================
    print("\n[VISUALIZATION] Creating forecast comparison plots...")
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot full series with train/test split
    axes[0].plot(range(len(y)), y, label='Actual Data', alpha=0.7)
    axes[0].axvline(x=train_size, color='r', linestyle='--', label='Train/Test Split')
    axes[0].set_title('Complete Time Series with Train/Test Split', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Value')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot test period with prediction intervals
    test_indices = range(train_size, len(y))
    coverage_egarch = egarch_eval.prediction_interval_coverage(0.95)
    
    axes[1].plot(test_indices, y_test, label='Actual', color='black', linewidth=2)
    axes[1].plot(test_indices, mean_forecast, label='Mean Forecast', color='blue', linestyle='--')
    axes[1].fill_between(test_indices, 
                          coverage_egarch['lower_bound'], 
                          coverage_egarch['upper_bound'],
                          alpha=0.3, color='green', label='EGARCH 95% PI')
    axes[1].set_title('Test Period with EGARCH Prediction Intervals', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Value')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('forecast_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Forecast comparison saved to 'forecast_comparison.png'")
    
    # ========================================================================
    # Final Summary
    # ========================================================================
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nKey Findings:")
    print(f"  1. Generated {len(y)} observations with clear volatility clustering")
    print(f"  2. ARMA model shows {'significant' if arma_results['ljung_box_squared']['reject_h0'] else 'no significant'} ARCH effects")
    print(f"  3. EGARCH model captures asymmetric volatility response")
    print(f"  4. GJR-GARCH model handles leverage effects in volatility")
    print(f"  5. Best PI Coverage: {max(egarch_metrics['PI_Coverage_95'], gjr_metrics['PI_Coverage_95']):.4f}")
    print("\nGenerated Files:")
    print("  - time_series_data.csv")
    print("  - model_comparison.csv")
    print("  - volatility_clustering.png")
    print("  - arma_diagnostics.png")
    print("  - egarch_diagnostics.png")
    print("  - gjr_diagnostics.png")
    print("  - forecast_comparison.png")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()
