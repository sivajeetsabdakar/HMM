"""
Main script to run the complete HMM analysis pipeline.
Run this script to execute all parts of the assignment.
"""

import sys
import os

# Add parent directory to path to import modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from src.data_collection import download_stock_data, preprocess_returns, visualize_returns
from src.hmm_modeling import fit_hmm, analyze_hmm_parameters
from src.visualization import plot_hidden_states_over_time, plot_transition_matrix, plot_comprehensive_visualization
from src.analysis import analyze_transition_matrix, identify_regime_periods, predict_next_state, forecast_states, compare_models
from datetime import datetime
import pandas as pd

def main():
    """
    Main function to run the complete HMM analysis.
    """
    print("="*70)
    print("Gaussian Hidden Markov Model for Financial Time Series Analysis")
    print("="*70)
    
    # ========================================================================
    # CONFIGURATION - Modify these parameters
    # ========================================================================
    ticker = "AAPL"  # Stock symbol (e.g., "AAPL", "TSLA", "MSFT", "^GSPC")
    start_date = "2014-01-01"  # At least 10 years recommended
    end_date = datetime.now().strftime("%Y-%m-%d")
    n_states = 2  # Number of hidden states (start with 2, can try 3, 4 for bonus)
    # ========================================================================
    
    # Part 1: Data Collection and Preprocessing
    print("\n" + "="*70)
    print("PART 1: Data Collection and Preprocessing")
    print("="*70)
    
    # Download data
    stock_data = download_stock_data(ticker, start_date, end_date, save=True)
    
    # Preprocess returns
    returns, prices = preprocess_returns(stock_data, remove_outliers=True)
    
    # Visualize returns
    visualize_returns(returns, ticker, save_plot=True)
    
    # Part 2: Gaussian Hidden Markov Model
    print("\n" + "="*70)
    print("PART 2: Gaussian Hidden Markov Model")
    print("="*70)
    
    # Fit HMM
    model, hidden_states, returns_df = fit_hmm(returns, n_states=n_states)
    
    # Analyze parameters
    params = analyze_hmm_parameters(model, returns_df, n_states)
    transition_matrix = params['transition_matrix']
    
    # Part 3: Interpretation and Inference
    print("\n" + "="*70)
    print("PART 3: Interpretation and Inference")
    print("="*70)
    
    # Analyze transition matrix
    durations = analyze_transition_matrix(transition_matrix)
    
    # Identify regime periods
    regime_periods = identify_regime_periods(returns_df, min_duration=30)
    
    # Part 4: Evaluation and Visualization
    print("\n" + "="*70)
    print("PART 4: Evaluation and Visualization")
    print("="*70)
    
    # Visualize hidden states
    plot_hidden_states_over_time(returns_df, ticker, n_states, save_plot=True)
    
    # Visualize transition matrix
    plot_transition_matrix(transition_matrix, save_plot=True)
    
    # Comprehensive visualization
    plot_comprehensive_visualization(prices, returns_df, ticker, n_states, save_plot=True)
    
    # Model evaluation - compare different numbers of states
    print("\n" + "="*70)
    print("Model Evaluation: Comparing Different Numbers of States")
    print("="*70)
    returns_array = returns.values.reshape(-1, 1)
    comparison_df, results = compare_models(returns_array, state_numbers=[2, 3, 4])
    
    # Part 5: Conclusions and Insights
    print("\n" + "="*70)
    print("PART 5: Conclusions and Insights")
    print("="*70)
    
    # Future state prediction
    current_state = returns_df.iloc[-1]['State']
    predicted_state, confidence, all_probs = predict_next_state(current_state, transition_matrix)
    
    print(f"\nCurrent State (most recent): {current_state}")
    print(f"Predicted Next State: {predicted_state}")
    print(f"Confidence: {confidence:.4f}")
    print(f"All State Probabilities: {all_probs}")
    
    # Forecast multiple steps ahead
    forecast = forecast_states(current_state, transition_matrix, n_steps=10)
    print("\n10-Step Ahead Forecast:")
    print(forecast.to_string(index=False))
    
    # Summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE! ✓")
    print("="*70)
    print(f"\nAll results saved to:")
    print(f"  - Data: data/stock_data/{ticker}_historical_data.csv")
    print(f"  - Plots: results/plots/")
    print(f"\nNext steps:")
    print(f"  1. Review the visualizations in results/plots/")
    print(f"  2. Interpret the hidden states and market regimes")
    print(f"  3. Write your analysis report")
    print(f"  4. (Optional) Try bonus tasks with more states or different stocks")
    
    return {
        'model': model,
        'returns_df': returns_df,
        'prices': prices,
        'returns': returns,
        'transition_matrix': transition_matrix,
        'regime_periods': regime_periods,
        'comparison_df': comparison_df
    }

if __name__ == "__main__":
    results = main()

