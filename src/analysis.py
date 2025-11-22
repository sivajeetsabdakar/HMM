"""
Part 3 & 5: Interpretation, Inference, and Analysis
Analyze HMM results, interpret hidden states, and make predictions.
"""

import pandas as pd
import numpy as np

def analyze_transition_matrix(transition_matrix):
    """
    Analyze the transition matrix and calculate expected durations.
    
    Parameters:
    - transition_matrix: Transition probability matrix
    
    Returns:
    - Dictionary with analysis results
    """
    n_states = transition_matrix.shape[0]
    
    print("\n" + "="*60)
    print("Transition Matrix Analysis")
    print("="*60)
    
    print(f"\nTransition Matrix:")
    print(transition_matrix)
    
    # Calculate expected duration in each state
    # Expected duration = 1 / (1 - self-transition probability)
    durations = {}
    for i in range(n_states):
        self_transition = transition_matrix[i, i]
        expected_duration = 1 / (1 - self_transition)
        durations[i] = expected_duration
        
        print(f"\nState {i}:")
        print(f"  Self-transition probability: {self_transition:.4f}")
        print(f"  Expected duration (days): {expected_duration:.2f}")
        print(f"  Expected duration (weeks): {expected_duration/5:.2f}")
        print(f"  Expected duration (months): {expected_duration/21:.2f}")
    
    return durations

def identify_regime_periods(returns_df, min_duration=30):
    """
    Identify periods where each state persists for significant duration.
    
    Parameters:
    - returns_df: DataFrame with Date, Returns, and State columns
    - min_duration: Minimum duration (days) to consider a regime period
    
    Returns:
    - DataFrame with regime periods
    """
    regime_periods = []
    current_state = returns_df.iloc[0]['State']
    start_date = returns_df.iloc[0]['Date']
    duration = 1
    
    for i in range(1, len(returns_df)):
        if returns_df.iloc[i]['State'] == current_state:
            duration += 1
        else:
            if duration >= min_duration:
                regime_periods.append({
                    'State': current_state,
                    'Start': start_date,
                    'End': returns_df.iloc[i-1]['Date'],
                    'Duration': duration
                })
            current_state = returns_df.iloc[i]['State']
            start_date = returns_df.iloc[i]['Date']
            duration = 1
    
    # Add last period
    if duration >= min_duration:
        regime_periods.append({
            'State': current_state,
            'Start': start_date,
            'End': returns_df.iloc[-1]['Date'],
            'Duration': duration
        })
    
    regime_df = pd.DataFrame(regime_periods)
    
    if len(regime_df) > 0:
        print("\n" + "="*60)
        print(f"Major Regime Periods (duration >= {min_duration} days)")
        print("="*60)
        print(regime_df.to_string(index=False))
    else:
        print(f"\nNo regime periods found with duration >= {min_duration} days")
    
    return regime_df

def predict_next_state(current_state, transition_matrix):
    """
    Predict next state based on current state and transition matrix.
    
    Parameters:
    - current_state: Current hidden state
    - transition_matrix: Transition probability matrix
    
    Returns:
    - Predicted state, confidence, and all state probabilities
    """
    next_state_probs = transition_matrix[current_state, :]
    predicted_state = np.argmax(next_state_probs)
    confidence = next_state_probs[predicted_state]
    
    return predicted_state, confidence, next_state_probs

def forecast_states(current_state, transition_matrix, n_steps=10):
    """
    Forecast states for n steps ahead.
    
    Parameters:
    - current_state: Current hidden state
    - transition_matrix: Transition probability matrix
    - n_steps: Number of steps to forecast
    
    Returns:
    - DataFrame with forecast
    """
    forecast = []
    state = current_state
    
    for step in range(n_steps):
        state_probs = transition_matrix[state, :]
        state = np.argmax(state_probs)
        forecast.append({
            'Step': step + 1,
            'State': state,
            'Probability': state_probs[state]
        })
    
    return pd.DataFrame(forecast)

def compare_models(returns_array, state_numbers=[2, 3, 4]):
    """
    Compare HMM models with different numbers of states.
    
    Parameters:
    - returns_array: 2D array of returns data
    - state_numbers: List of state numbers to test
    
    Returns:
    - DataFrame with comparison results
    """
    from hmmlearn import hmm
    import warnings
    warnings.filterwarnings('ignore')
    
    results = {}
    successful_models = []
    
    for n in state_numbers:
        try:
            print(f"\nFitting {n}-state model...")
            model_n = hmm.GaussianHMM(
                n_components=n, 
                covariance_type="full", 
                n_iter=200,  # Increased iterations
                random_state=42,
                tol=1e-2  # Relaxed tolerance
            )
            model_n.fit(returns_array)
            
            # Calculate log likelihood
            log_likelihood = model_n.score(returns_array)
            
            # Check for invalid values
            if not np.isfinite(log_likelihood):
                print(f"  ⚠ Warning: {n}-state model produced invalid log likelihood, skipping")
                continue
            
            # Calculate AIC and BIC (approximate)
            n_params = n * n + n * 2 - 1  # transition matrix + means + covariances
            aic = -2 * log_likelihood + 2 * n_params
            bic = -2 * log_likelihood + np.log(len(returns_array)) * n_params
            
            results[n] = {
                'log_likelihood': log_likelihood,
                'AIC': aic,
                'BIC': bic,
                'means': model_n.means_.flatten(),
                'covariances': model_n.covars_.flatten(),
                'model': model_n
            }
            successful_models.append(n)
            
            print(f"  ✓ {n} States Model:")
            print(f"    Log Likelihood: {log_likelihood:.2f}")
            print(f"    AIC: {aic:.2f}")
            print(f"    BIC: {bic:.2f}")
            
        except (ValueError, np.linalg.LinAlgError) as e:
            print(f"  ✗ {n}-state model failed due to numerical issues")
            print(f"    Error: {str(e)[:100]}...")  # Truncate long error messages
            print(f"    This is common with higher state numbers. Continuing with successful models...")
            continue
        except Exception as e:
            print(f"  ✗ {n}-state model failed: {type(e).__name__}")
            print(f"    Error: {str(e)[:100]}...")
            print(f"    Continuing with successful models...")
            continue
    
    if len(successful_models) == 0:
        print("\n⚠ Warning: No models could be fitted successfully")
        return pd.DataFrame(), {}
    
    # Create comparison dataframe only for successful models
    comparison_df = pd.DataFrame({
        'States': successful_models,
        'Log_Likelihood': [results[n]['log_likelihood'] for n in successful_models],
        'AIC': [results[n]['AIC'] for n in successful_models],
        'BIC': [results[n]['BIC'] for n in successful_models]
    })
    
    print("\n" + "="*60)
    print("Model Comparison (Successful Models Only)")
    print("="*60)
    print(comparison_df.to_string(index=False))
    
    if len(successful_models) < len(state_numbers):
        print(f"\nNote: {len(state_numbers) - len(successful_models)} model(s) failed to fit.")
        print("This is normal - some state numbers may not be suitable for your data.")
    
    return comparison_df, results

