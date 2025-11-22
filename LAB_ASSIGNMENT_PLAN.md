# Lab Assignment 5: Submission - Implementation Plan

## Gaussian Hidden Markov Models for Financial Time Series Analysis

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Part 1: Data Collection and Preprocessing](#part-1-data-collection-and-preprocessing)
3. [Part 2: Gaussian Hidden Markov Model](#part-2-gaussian-hidden-markov-model)
4. [Part 3: Interpretation and Inference](#part-3-interpretation-and-inference)
5. [Part 4: Evaluation and Visualization](#part-4-evaluation-and-visualization)
6. [Part 5: Conclusions and Insights](#part-5-conclusions-and-insights)
7. [Bonus Tasks](#bonus-tasks-optional)
8. [Deliverables](#deliverables)

---

## Problem Statement

The goal of this lab assignment is to analyze financial time series data using Gaussian Hidden Markov Models (HMMs). The HMM is employed to identify hidden market regimes (e.g., periods of high and low volatility) and model the dynamics of financial returns. The task involves collecting real-world financial data, modeling it with HMM, and interpreting the results to draw insights about market conditions.

**Objective**: Model the hidden regimes of a financial time series, such as stock returns or index performance, using a Gaussian Hidden Markov Model. Financial markets often exhibit distinct periods of different volatility or risk levels, and these periods may not be directly observable. Gaussian HMM allows you to infer these hidden states (e.g., bull and bear markets) from observable data, such as stock price returns.

**Data Source**: Use Yahoo Finance API to download historical stock price data.

---

## Part 1: Data Collection and Preprocessing

##### Step 1.1: Data Acquisition
**What to do:**
- Use Yahoo Finance API (`yfinance` library in Python) to download historical stock data
- Choose a stock (e.g., Apple, Tesla) or index (e.g., S&P 500)
- Download at least 10 years of historical data
- Include: Date, Open, High, Low, Close, Adjusted Close, Volume

**Code to write:**
```python
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Download data
ticker = "AAPL"  # or "TSLA", "^GSPC" for S&P 500
start_date = "2014-01-01"
end_date = datetime.now().strftime("%Y-%m-%d")

stock_data = yf.download(ticker, start=start_date, end=end_date)

# Save to CSV file in data/stock_data directory
import os
os.makedirs('data/stock_data', exist_ok=True)
stock_data.to_csv(f"data/stock_data/{ticker}_historical_data.csv")
print(f"Data saved to: data/stock_data/{ticker}_historical_data.csv")
```

**Deliverables:**
- CSV file with historical stock data saved in `data/stock_data/`
- Data summary (date range, number of records)

---

##### Step 1.2: Preprocessing
**What to do:**
- Extract adjusted closing prices
- Calculate daily returns: `return_t = (price_t - price_{t-1}) / price_{t-1}`
- Handle missing values (forward fill or drop)
- Remove outliers if necessary
- Check for data quality issues

**Code to write:**
```python
# Extract adjusted close prices
prices = stock_data['Adj Close'].copy()

# Calculate daily returns
returns = prices.pct_change().dropna()

# Handle missing values
returns = returns.ffill().dropna()  # Forward fill, then drop any remaining NaN

# Remove extreme outliers (optional)
Q1 = returns.quantile(0.01)
Q3 = returns.quantile(0.99)
returns = returns[(returns >= Q1) & (returns <= Q3)]

# Visualize returns
plt.figure(figsize=(12, 6))
plt.plot(returns.index, returns.values)
plt.title(f'{ticker} Daily Returns')
plt.xlabel('Date')
plt.ylabel('Returns')
plt.grid(True)
plt.savefig('returns_plot.png')
```

**Deliverables:**
- Processed returns data
- Visualization of returns over time
- Summary statistics (mean, std, min, max)

---

#### Part 2: Gaussian Hidden Markov Model

##### Step 2.1: Fitting the Model
**What to do:**
- Use `hmmlearn` library to fit Gaussian HMM
- Choose number of hidden states (start with 2: high/low volatility)
- Fit model to returns data
- Predict hidden states for entire time series

**Code to write:**
```python
from hmmlearn import hmm
import warnings
warnings.filterwarnings('ignore')

# Prepare data for HMM (needs to be 2D array)
returns_array = returns.values.reshape(-1, 1)

# Fit Gaussian HMM with 2 states
n_states = 2
model = hmm.GaussianHMM(n_components=n_states, covariance_type="full", n_iter=100)
model.fit(returns_array)

# Predict hidden states
hidden_states = model.predict(returns_array)

# Add states to dataframe
returns_df = pd.DataFrame({
    'Date': returns.index,
    'Returns': returns.values,
    'State': hidden_states
})
```

**Deliverables:**
- Fitted HMM model
- Predicted hidden states for all time points

---

##### Step 2.2: Parameter Analysis
**What to do:**
- Extract mean and variance for each hidden state
- Interpret states (e.g., State 0 = low volatility, State 1 = high volatility)
- Calculate state-specific statistics

**Code to write:**
```python
# Extract model parameters
means = model.means_.flatten()
covariances = model.covars_.flatten()
transition_matrix = model.transmat_

print("HMM Parameters:")
print(f"Means: {means}")
print(f"Variances: {covariances}")
print(f"\nTransition Matrix:\n{transition_matrix}")

# Analyze each state
for i in range(n_states):
    state_returns = returns_df[returns_df['State'] == i]['Returns']
    print(f"\nState {i}:")
    print(f"  Mean: {state_returns.mean():.6f}")
    print(f"  Std: {state_returns.std():.6f}")
    print(f"  Count: {len(state_returns)}")
    print(f"  Percentage: {len(state_returns)/len(returns_df)*100:.2f}%")
```

**Deliverables:**
- Mean and variance for each state
- Interpretation of each state (bull/bear, high/low volatility)
- State distribution statistics

---

#### Part 3: Interpretation and Inference

##### Step 3.1: Inferred Hidden States Analysis
**What to do:**
- Identify time periods for each hidden state
- Analyze transitions between states
- Visualize states over time

**Code to write:**
```python
# Visualize hidden states over time
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# Plot returns with state coloring
ax1 = axes[0]
for state in range(n_states):
    mask = returns_df['State'] == state
    ax1.scatter(returns_df[mask]['Date'], returns_df[mask]['Returns'],
               label=f'State {state}', alpha=0.6, s=10)
ax1.set_title(f'{ticker} Returns Colored by Hidden State')
ax1.set_xlabel('Date')
ax1.set_ylabel('Returns')
ax1.legend()
ax1.grid(True)

# Plot state sequence
ax2 = axes[1]
ax2.plot(returns_df['Date'], returns_df['State'], marker='o', markersize=2)
ax2.set_title('Hidden State Sequence Over Time')
ax2.set_xlabel('Date')
ax2.set_ylabel('State')
ax2.set_yticks(range(n_states))
ax2.grid(True)

plt.tight_layout()
plt.savefig('hidden_states_analysis.png', dpi=300)
```

**Deliverables:**
- Visualization of returns colored by hidden states
- State sequence timeline
- Identification of major regime periods

---

##### Step 3.2: Transition Matrix Analysis
**What to do:**
- Analyze transition probabilities
- Calculate expected duration in each state
- Understand state switching behavior

**Code to write:**
```python
# Analyze transition matrix
print("Transition Matrix Analysis:")
print(transition_matrix)

# Calculate expected duration in each state
# Expected duration = 1 / (1 - self-transition probability)
for i in range(n_states):
    self_transition = transition_matrix[i, i]
    expected_duration = 1 / (1 - self_transition)
    print(f"\nState {i}:")
    print(f"  Self-transition probability: {self_transition:.4f}")
    print(f"  Expected duration (days): {expected_duration:.2f}")

# Visualize transition matrix
plt.figure(figsize=(8, 6))
plt.imshow(transition_matrix, cmap='Blues', aspect='auto')
plt.colorbar()
plt.title('State Transition Matrix')
plt.xlabel('To State')
plt.ylabel('From State')
plt.xticks(range(n_states))
plt.yticks(range(n_states))
for i in range(n_states):
    for j in range(n_states):
        plt.text(j, i, f'{transition_matrix[i, j]:.3f}',
                ha='center', va='center', color='white' if transition_matrix[i, j] > 0.5 else 'black')
plt.savefig('transition_matrix.png', dpi=300)
```

**Deliverables:**
- Transition matrix visualization
- Expected duration in each state
- Interpretation of state switching probabilities

---

#### Part 4: Evaluation and Visualization

##### Step 4.1: Comprehensive Visualization
**What to do:**
- Plot stock prices with state coloring
- Plot returns with state coloring
- Create side-by-side comparisons
- Add annotations for major events

**Code to write:**
```python
# Plot stock prices with state coloring
fig, axes = plt.subplots(3, 1, figsize=(15, 12))

# Plot 1: Stock prices
ax1 = axes[0]
prices_with_states = pd.DataFrame({
    'Date': prices.index,
    'Price': prices.values
})
prices_with_states = prices_with_states.merge(
    returns_df[['Date', 'State']], on='Date', how='inner'
)

for state in range(n_states):
    mask = prices_with_states['State'] == state
    ax1.plot(prices_with_states[mask]['Date'], prices_with_states[mask]['Price'],
            label=f'State {state}', alpha=0.7, linewidth=1)
ax1.set_title(f'{ticker} Stock Price with Hidden States')
ax1.set_ylabel('Price ($)')
ax1.legend()
ax1.grid(True)

# Plot 2: Returns with states
ax2 = axes[1]
for state in range(n_states):
    mask = returns_df['State'] == state
    ax2.scatter(returns_df[mask]['Date'], returns_df[mask]['Returns'],
               label=f'State {state}', alpha=0.5, s=5)
ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
ax2.set_title('Daily Returns with Hidden States')
ax2.set_ylabel('Returns')
ax2.legend()
ax2.grid(True)

# Plot 3: State distribution
ax3 = axes[2]
state_counts = returns_df['State'].value_counts().sort_index()
ax3.bar(state_counts.index, state_counts.values)
ax3.set_title('Distribution of Hidden States')
ax3.set_xlabel('State')
ax3.set_ylabel('Count')
ax3.set_xticks(range(n_states))
ax3.grid(True, axis='y')

plt.tight_layout()
plt.savefig('comprehensive_visualization.png', dpi=300)
```

**Deliverables:**
- Comprehensive visualization plots
- Clear differentiation between market regimes

---

##### Step 4.2: Model Evaluation
**What to do:**
- Evaluate how well HMM captures market dynamics
- Test with different numbers of states (2, 3, 4)
- Compare model performance
- Analyze volatility patterns

**Code to write:**
```python
# Test different numbers of states
state_numbers = [2, 3, 4]
results = {}

for n in state_numbers:
    model_n = hmm.GaussianHMM(n_components=n, covariance_type="full", n_iter=100)
    model_n.fit(returns_array)
    hidden_states_n = model_n.predict(returns_array)
    
    # Calculate log likelihood
    log_likelihood = model_n.score(returns_array)
    
    # Calculate AIC and BIC (approximate)
    n_params = n * n + n * 2 - 1  # transition matrix + means + covariances
    aic = -2 * log_likelihood + 2 * n_params
    bic = -2 * log_likelihood + np.log(len(returns_array)) * n_params
    
    results[n] = {
        'model': model_n,
        'states': hidden_states_n,
        'log_likelihood': log_likelihood,
        'AIC': aic,
        'BIC': bic,
        'means': model_n.means_.flatten(),
        'covariances': model_n.covars_.flatten()
    }
    
    print(f"\n{n} States Model:")
    print(f"  Log Likelihood: {log_likelihood:.2f}")
    print(f"  AIC: {aic:.2f}")
    print(f"  BIC: {bic:.2f}")

# Compare models
comparison_df = pd.DataFrame({
    'States': state_numbers,
    'Log_Likelihood': [results[n]['log_likelihood'] for n in state_numbers],
    'AIC': [results[n]['AIC'] for n in state_numbers],
    'BIC': [results[n]['BIC'] for n in state_numbers]
})
print("\nModel Comparison:")
print(comparison_df)
```

**Deliverables:**
- Model comparison table
- Selection of optimal number of states
- Discussion of model fit

---

#### Part 5: Conclusions and Insights

##### Step 5.1: Market Regime Interpretation
**What to do:**
- Summarize identified market regimes
- Describe characteristics of each state
- Link to real-world events if possible
- Discuss implications for financial decision-making

**Code to write:**
```python
# Identify major regime periods
def identify_regime_periods(returns_df, min_duration=30):
    """Identify periods where each state persists"""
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
    
    return pd.DataFrame(regime_periods)

regime_periods = identify_regime_periods(returns_df)
print("Major Regime Periods:")
print(regime_periods)
```

**Deliverables:**
- Summary of market regimes
- Characteristics of each state
- Discussion of financial implications

---

##### Step 5.2: Future State Prediction
**What to do:**
- Predict most likely future state based on recent data
- Use transition matrix for short-term forecasting
- Discuss limitations and applications

**Code to write:**
```python
# Predict future state
def predict_next_state(current_state, transition_matrix):
    """Predict next state based on current state and transition matrix"""
    next_state_probs = transition_matrix[current_state, :]
    predicted_state = np.argmax(next_state_probs)
    confidence = next_state_probs[predicted_state]
    return predicted_state, confidence, next_state_probs

# Get current state (most recent)
current_state = returns_df.iloc[-1]['State']
predicted_state, confidence, all_probs = predict_next_state(current_state, transition_matrix)

print(f"Current State: {current_state}")
print(f"Predicted Next State: {predicted_state}")
print(f"Confidence: {confidence:.4f}")
print(f"All State Probabilities: {all_probs}")

# Forecast multiple steps ahead
def forecast_states(current_state, transition_matrix, n_steps=5):
    """Forecast states for n steps ahead"""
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

forecast = forecast_states(current_state, transition_matrix, n_steps=10)
print("\n10-Step Ahead Forecast:")
print(forecast)
```

**Deliverables:**
- Future state prediction
- Short-term forecast
- Discussion of forecasting limitations

---

### Bonus Tasks (Optional)

#### Bonus 1: Extended HMM with More States
**What to do:**
- Fit HMM with 3, 4, or 5 states
- Identify additional regimes (e.g., extreme volatility, stable growth)
- Compare with 2-state model

**Code to write:**
```python
# Fit 4-state model
model_4state = hmm.GaussianHMM(n_components=4, covariance_type="full", n_iter=200)
model_4state.fit(returns_array)
states_4 = model_4state.predict(returns_array)

# Analyze 4-state model
for i in range(4):
    state_returns = returns[states_4 == i]
    print(f"State {i}: Mean={state_returns.mean():.6f}, Std={state_returns.std():.6f}")
```

---

#### Bonus 2: Compare Different Financial Instruments
**What to do:**
- Apply HMM to multiple stocks/indices
- Compare regime characteristics across assets
- Analyze correlation between regimes

**Code to write:**
```python
# Compare multiple stocks
tickers = ["AAPL", "TSLA", "MSFT", "^GSPC"]
results_multi = {}

for ticker in tickers:
    data = yf.download(ticker, start=start_date, end=end_date)
    returns_ticker = data['Adj Close'].pct_change().dropna()
    returns_array_ticker = returns_ticker.values.reshape(-1, 1)
    
    model_ticker = hmm.GaussianHMM(n_components=2, covariance_type="full")
    model_ticker.fit(returns_array_ticker)
    states_ticker = model_ticker.predict(returns_array_ticker)
    
    results_multi[ticker] = {
        'model': model_ticker,
        'states': states_ticker,
        'means': model_ticker.means_.flatten(),
        'covariances': model_ticker.covars_.flatten()
    }

# Compare results
for ticker, result in results_multi.items():
    print(f"\n{ticker}:")
    print(f"  Means: {result['means']}")
    print(f"  Variances: {result['covariances']}")
```

---

### Deliverables Summary

1. **Analysis Report** (Markdown/PDF):
   - Introduction and problem statement
   - Data collection and preprocessing steps
   - HMM model fitting and parameter analysis
   - Interpretation of hidden states
   - Transition matrix analysis
   - Visualizations with explanations
   - Model evaluation and comparison
   - Market regime interpretation
   - Future state prediction
   - Conclusions and insights
   - References

2. **Code Implementation** (Python):
   - `data_collection.py`: Download and preprocess data
   - `hmm_modeling.py`: Fit HMM and predict states
   - `visualization.py`: Create all visualizations
   - `analysis.py`: Interpret results and make predictions
   - `main.py`: Main script to run entire pipeline
   - `requirements.txt`: Python dependencies
   - `README.md`: Instructions for running code

3. **Git Repository Structure**:
   ```
   lab02/
   ├── README.md
   ├── requirements.txt
   ├── data/
   │   └── [ticker]_historical_data.csv
   ├── src/
   │   ├── data_collection.py
   │   ├── hmm_modeling.py
   │   ├── visualization.py
   │   ├── analysis.py
   │   └── main.py
   ├── results/
   │   ├── plots/
   │   └── analysis_report.md
   └── .gitignore
   ```

---

## Resources and References

### For HMM:
- `hmmlearn` documentation: https://hmmlearn.readthedocs.io/
- `yfinance` documentation: https://pypi.org/project/yfinance/
- Hidden Markov Models in Python: https://hmmlearn.readthedocs.io/en/latest/

### Data Sources:
- Yahoo Finance for stock data: https://finance.yahoo.com/

---

## Notes

1. **Reproducibility**: Always set random seeds for experiments that require random initialization.

2. **Data Handling**: Ensure proper handling of missing values and data quality checks.

3. **Visualization**: Create clear, publication-quality plots with proper labels and legends.

4. **Documentation**: Document all parameter choices and their justifications.

5. **Code Organization**: Keep code modular and reusable.

6. **Testing**: Test code on small datasets first before running on full data.

7. **Time Frame**: Use at least 10 years of historical data to capture long-term trends and market regimes.

8. **State Selection**: Start with 2 states (high/low volatility) and experiment with more states for bonus tasks.

Good luck with your lab assignment! 🚀

