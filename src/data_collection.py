"""
Part 1: Data Collection and Preprocessing
Download historical stock data from Yahoo Finance and preprocess it for HMM analysis.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os

def download_stock_data(ticker, start_date, end_date=None, save=True):
    """
    Download historical stock data from Yahoo Finance.
    
    Parameters:
    - ticker: Stock symbol (e.g., "AAPL", "TSLA", "^GSPC")
    - start_date: Start date in "YYYY-MM-DD" format
    - end_date: End date in "YYYY-MM-DD" format (default: today)
    - save: Whether to save data to CSV (default: True)
    
    Returns:
    - DataFrame with stock data
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    print(f"Downloading data for {ticker}...")
    print(f"Date range: {start_date} to {end_date}")
    
    # Download data (without auto_adjust to get both Close and Adj Close)
    stock_data = yf.download(ticker, start=start_date, end=end_date, progress=True)
    
    if stock_data.empty:
        raise ValueError(f"No data downloaded for {ticker}. Check ticker symbol and date range.")
    
    print(f"\n✓ Downloaded {len(stock_data)} records")
    print(f"Original columns: {list(stock_data.columns)}")
    print(f"Column type: {type(stock_data.columns)}")
    
    # Handle MultiIndex columns (when downloading single ticker)
    if isinstance(stock_data.columns, pd.MultiIndex):
        # Flatten MultiIndex columns - keep only the first level
        stock_data.columns = stock_data.columns.get_level_values(0)
        print(f"Flattened columns: {list(stock_data.columns)}")
    
    # Ensure we have the required columns
    if 'Adj Close' not in stock_data.columns and 'Close' not in stock_data.columns:
        print(f"\n⚠ Available columns: {list(stock_data.columns)}")
        raise ValueError("Neither 'Adj Close' nor 'Close' column found. Available columns listed above.")
    
    # Save to CSV if requested
    if save:
        os.makedirs('data/stock_data', exist_ok=True)
        output_file = f"data/stock_data/{ticker}_historical_data.csv"
        stock_data.to_csv(output_file)
        print(f"✓ Data saved to: {output_file}")
    
    return stock_data

def preprocess_returns(stock_data, remove_outliers=True):
    """
    Preprocess stock data: extract adjusted close prices and calculate daily returns.
    
    Parameters:
    - stock_data: DataFrame with stock data from yfinance
    - remove_outliers: Whether to remove extreme outliers (default: True)
    
    Returns:
    - Series with daily returns
    - Series with adjusted closing prices
    """
    # Extract adjusted close prices
    # yfinance may return MultiIndex columns, so check after flattening
    print(f"\nChecking for price columns...")
    print(f"Available columns: {list(stock_data.columns)}")
    
    if 'Adj Close' in stock_data.columns:
        prices = stock_data['Adj Close'].copy()
        print("✓ Using 'Adj Close' column")
    elif 'Close' in stock_data.columns:
        # If Adj Close not available, use Close (for single ticker, Close is usually adjusted)
        print("⚠ Note: 'Adj Close' not found, using 'Close' column")
        print("  (For single ticker downloads, 'Close' is typically adjusted)")
        prices = stock_data['Close'].copy()
    else:
        print(f"Error: Available columns are: {list(stock_data.columns)}")
        raise ValueError("Neither 'Adj Close' nor 'Close' column found in data")
    
    # Calculate daily returns: return_t = (price_t - price_{t-1}) / price_{t-1}
    returns = prices.pct_change().dropna()
    
    # Handle missing values (forward fill, then drop any remaining NaN)
    returns = returns.ffill().dropna()
    
    # Remove extreme outliers (optional)
    if remove_outliers:
        Q1 = returns.quantile(0.01)
        Q3 = returns.quantile(0.99)
        before_count = len(returns)
        returns = returns[(returns >= Q1) & (returns <= Q3)]
        removed = before_count - len(returns)
        if removed > 0:
            print(f"Removed {removed} extreme outliers ({removed/before_count*100:.2f}%)")
    
    print(f"\n✓ Preprocessing complete")
    print(f"  Returns data points: {len(returns)}")
    print(f"  Date range: {returns.index[0]} to {returns.index[-1]}")
    print(f"\nReturns statistics:")
    print(f"  Mean: {returns.mean():.6f}")
    print(f"  Std: {returns.std():.6f}")
    print(f"  Min: {returns.min():.6f}")
    print(f"  Max: {returns.max():.6f}")
    
    return returns, prices

def visualize_returns(returns, ticker, save_plot=True):
    """
    Visualize daily returns over time.
    
    Parameters:
    - returns: Series with daily returns
    - ticker: Stock symbol for plot title
    - save_plot: Whether to save the plot (default: True)
    """
    plt.figure(figsize=(12, 6))
    plt.plot(returns.index, returns.values, linewidth=0.5, alpha=0.7)
    plt.title(f'{ticker} Daily Returns', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Returns', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    
    if save_plot:
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{ticker}_returns_plot.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to: results/plots/{ticker}_returns_plot.png")
    
    plt.show()

def main():
    """
    Main function to download and preprocess stock data.
    Modify the parameters below for your analysis.
    """
    # Configuration
    ticker = "AAPL"  # Change to your preferred stock/index
    start_date = "2014-01-01"  # At least 10 years recommended
    end_date = datetime.now().strftime("%Y-%m-%d")
    
    print("="*60)
    print("Part 1: Data Collection and Preprocessing")
    print("="*60)
    
    # Step 1: Download data
    stock_data = download_stock_data(ticker, start_date, end_date, save=True)
    
    # Step 2: Preprocess returns
    returns, prices = preprocess_returns(stock_data, remove_outliers=True)
    
    # Step 3: Visualize returns
    visualize_returns(returns, ticker, save_plot=True)
    
    print("\n" + "="*60)
    print("Part 1 Complete! ✓")
    print("="*60)
    print("\nNext: Proceed to Part 2 - Gaussian Hidden Markov Model")
    print("Your returns data is ready for HMM analysis.")
    
    return returns, prices, stock_data

if __name__ == "__main__":
    returns, prices, stock_data = main()

