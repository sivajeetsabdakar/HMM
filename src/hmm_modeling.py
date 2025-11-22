"""
Part 2: Gaussian Hidden Markov Model
Fit HMM to financial returns data and analyze hidden market regimes.
"""

from hmmlearn import hmm
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def fit_hmm(returns, n_states=2, covariance_type='full', n_iter=100):
    """
    Fit Gaussian Hidden Markov Model to returns data.
    
    Parameters:
    - returns: Series or array with daily returns
    - n_states: Number of hidden states (default: 2)
    - covariance_type: Type of covariance matrix (default: 'full')
    - n_iter: Maximum number of iterations (default: 100)
    
    Returns:
    - Fitted HMM model
    - Predicted hidden states
    - DataFrame with returns and states
    """
    # Prepare data for HMM (needs to be 2D array)
    returns_array = returns.values.reshape(-1, 1)
    
    print(f"\nFitting Gaussian HMM with {n_states} states...")
    
    # Fit Gaussian HMM
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=42
    )
    model.fit(returns_array)
    
    # Predict hidden states
    hidden_states = model.predict(returns_array)
    
    # Create dataframe with returns and states
    returns_df = pd.DataFrame({
        'Date': returns.index,
        'Returns': returns.values,
        'State': hidden_states
    })
    
    print(f"✓ HMM fitted successfully")
    print(f"  Data points: {len(returns_df)}")
    print(f"  States: {n_states}")
    
    return model, hidden_states, returns_df

def analyze_hmm_parameters(model, returns_df, n_states):
    """
    Analyze HMM parameters: means, variances, and transition matrix.
    
    Parameters:
    - model: Fitted HMM model
    - returns_df: DataFrame with returns and states
    - n_states: Number of hidden states
    
    Returns:
    - Dictionary with analysis results
    """
    # Extract model parameters
    means = model.means_.flatten()
    covariances = model.covars_.flatten()
    transition_matrix = model.transmat_
    
    print("\n" + "="*60)
    print("HMM Parameters Analysis")
    print("="*60)
    
    print(f"\nMeans (expected returns for each state):")
    for i, mean in enumerate(means):
        print(f"  State {i}: {mean:.6f}")
    
    print(f"\nVariances (volatility for each state):")
    for i, var in enumerate(covariances):
        print(f"  State {i}: {var:.6f} (std: {np.sqrt(var):.6f})")
    
    print(f"\nTransition Matrix (probabilities of switching between states):")
    print(transition_matrix)
    
    # Analyze each state from actual data
    print(f"\nState Analysis from Data:")
    for i in range(n_states):
        state_returns = returns_df[returns_df['State'] == i]['Returns']
        print(f"\nState {i}:")
        print(f"  Mean return: {state_returns.mean():.6f}")
        print(f"  Std return: {state_returns.std():.6f}")
        print(f"  Count: {len(state_returns)}")
        print(f"  Percentage: {len(state_returns)/len(returns_df)*100:.2f}%")
        
        # Interpret state
        if state_returns.mean() > 0:
            trend = "Bullish (positive returns)"
        else:
            trend = "Bearish (negative returns)"
        
        if state_returns.std() > returns_df['Returns'].std():
            volatility = "High volatility"
        else:
            volatility = "Low volatility"
        
        print(f"  Interpretation: {trend}, {volatility}")
    
    return {
        'means': means,
        'covariances': covariances,
        'transition_matrix': transition_matrix
    }

