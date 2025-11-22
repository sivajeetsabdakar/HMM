"""
Part 4: Evaluation and Visualization
Create visualizations for HMM analysis results.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_hidden_states_over_time(returns_df, ticker, n_states, save_plot=True):
    """
    Visualize hidden states over time.
    
    Parameters:
    - returns_df: DataFrame with Date, Returns, and State columns
    - ticker: Stock symbol for plot title
    - n_states: Number of hidden states
    - save_plot: Whether to save the plot
    """
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Plot 1: Returns colored by hidden state
    ax1 = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, n_states))
    
    for state in range(n_states):
        mask = returns_df['State'] == state
        ax1.scatter(returns_df[mask]['Date'], returns_df[mask]['Returns'],
                   label=f'State {state}', alpha=0.6, s=10, c=[colors[state]])
    
    ax1.set_title(f'{ticker} Returns Colored by Hidden State', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Returns', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    
    # Plot 2: State sequence over time
    ax2 = axes[1]
    ax2.plot(returns_df['Date'], returns_df['State'], marker='o', markersize=2, linewidth=0.5)
    ax2.set_title('Hidden State Sequence Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('State', fontsize=12)
    ax2.set_yticks(range(n_states))
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plot:
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{ticker}_hidden_states_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to: results/plots/{ticker}_hidden_states_analysis.png")
    
    plt.show()

def plot_transition_matrix(transition_matrix, save_plot=True):
    """
    Visualize the transition matrix.
    
    Parameters:
    - transition_matrix: Transition probability matrix
    - save_plot: Whether to save the plot
    """
    n_states = transition_matrix.shape[0]
    
    plt.figure(figsize=(8, 6))
    plt.imshow(transition_matrix, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(label='Probability')
    plt.title('State Transition Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('To State', fontsize=12)
    plt.ylabel('From State', fontsize=12)
    plt.xticks(range(n_states))
    plt.yticks(range(n_states))
    
    # Add text annotations
    for i in range(n_states):
        for j in range(n_states):
            plt.text(j, i, f'{transition_matrix[i, j]:.3f}',
                    ha='center', va='center',
                    color='white' if transition_matrix[i, j] > 0.5 else 'black',
                    fontweight='bold')
    
    plt.tight_layout()
    
    if save_plot:
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig('results/plots/transition_matrix.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to: results/plots/transition_matrix.png")
    
    plt.show()

def plot_comprehensive_visualization(prices, returns_df, ticker, n_states, save_plot=True):
    """
    Create comprehensive visualization with stock prices and returns colored by states.
    
    Parameters:
    - prices: Series with stock prices
    - returns_df: DataFrame with Date, Returns, and State columns
    - ticker: Stock symbol
    - n_states: Number of hidden states
    - save_plot: Whether to save the plot
    """
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    colors = plt.cm.tab10(np.linspace(0, 1, n_states))
    
    # Plot 1: Stock prices with state coloring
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
                label=f'State {state}', alpha=0.7, linewidth=1, c=colors[state])
    
    ax1.set_title(f'{ticker} Stock Price with Hidden States', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Returns with states
    ax2 = axes[1]
    for state in range(n_states):
        mask = returns_df['State'] == state
        ax2.scatter(returns_df[mask]['Date'], returns_df[mask]['Returns'],
                   label=f'State {state}', alpha=0.5, s=5, c=[colors[state]])
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    ax2.set_title('Daily Returns with Hidden States', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Returns', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: State distribution
    ax3 = axes[2]
    state_counts = returns_df['State'].value_counts().sort_index()
    bars = ax3.bar(state_counts.index, state_counts.values, color=colors[:n_states])
    ax3.set_title('Distribution of Hidden States', fontsize=14, fontweight='bold')
    ax3.set_xlabel('State', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_xticks(range(n_states))
    ax3.grid(True, axis='y', alpha=0.3)
    
    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_plot:
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{ticker}_comprehensive_visualization.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to: results/plots/{ticker}_comprehensive_visualization.png")
    
    plt.show()

