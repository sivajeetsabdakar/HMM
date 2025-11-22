# Lab Assignment 5: Gaussian Hidden Markov Models for Financial Time Series

## Overview

This project implements Gaussian Hidden Markov Models (HMMs) to analyze financial time series data and identify hidden market regimes (e.g., high/low volatility periods, bull/bear markets).

## Project Structure

```
lab02/
├── data/
│   └── stock_data/          # Downloaded stock data (CSV files)
├── src/
│   ├── data_collection.py   # Part 1: Download and preprocess data
│   ├── hmm_modeling.py      # Part 2: Fit HMM model
│   ├── visualization.py      # Part 4: Create visualizations
│   ├── analysis.py           # Part 3 & 5: Analysis and predictions
│   └── main.py              # Main script to run entire pipeline
├── results/
│   ├── plots/                # Generated visualizations
│   ├── models/               # Saved models (optional)
│   └── reports/              # Analysis reports
├── requirements.txt          # Python dependencies
├── test_python_setup.py      # Setup verification
├── test_yfinance_download.py # Test data download
├── LAB_ASSIGNMENT_PLAN.md    # Detailed implementation plan
└── SETUP_PREREQUISITES.md    # Setup guide
```

## Quick Start

### 1. Setup (if not done already)

```bash
# Activate virtual environment
# Windows:
venv\Scripts\activate
# or if using conda:
conda activate ailab

# Install packages
pip install -r requirements.txt

# Verify setup
python test_python_setup.py
python test_yfinance_download.py
```

### 2. Run Complete Analysis

```bash
# Run the main script (executes all parts)
python src/main.py
```

### 3. Run Individual Parts

```bash
# Part 1: Data Collection
python src/data_collection.py

# Part 2: HMM Modeling (requires data from Part 1)
# Import and use functions from hmm_modeling.py

# Or use the main.py script which runs everything
```

## Configuration

Edit `src/main.py` to configure:

```python
ticker = "AAPL"           # Stock symbol (e.g., "AAPL", "TSLA", "^GSPC")
start_date = "2014-01-01" # At least 10 years recommended
n_states = 2              # Number of hidden states (2, 3, or 4)
```

## Output Files

After running the analysis, you'll find:

- **Data**: `data/stock_data/{ticker}_historical_data.csv`
- **Plots**: 
  - `results/plots/{ticker}_returns_plot.png`
  - `results/plots/{ticker}_hidden_states_analysis.png`
  - `results/plots/transition_matrix.png`
  - `results/plots/{ticker}_comprehensive_visualization.png`

## Requirements

- Python 3.8+
- Packages listed in `requirements.txt`:
  - yfinance
  - pandas
  - numpy
  - hmmlearn
  - scipy
  - matplotlib
  - seaborn

## Assignment Parts

1. **Part 1**: Data Collection and Preprocessing
2. **Part 2**: Gaussian Hidden Markov Model
3. **Part 3**: Interpretation and Inference
4. **Part 4**: Evaluation and Visualization
5. **Part 5**: Conclusions and Insights

See `LAB_ASSIGNMENT_PLAN.md` for detailed step-by-step instructions.

## Notes

- Download at least 10 years of data for meaningful regime analysis
- Start with 2 states (high/low volatility), then experiment with more
- All plots are automatically saved to `results/plots/`
- Data is saved to `data/stock_data/` to avoid re-downloading

## Troubleshooting

- If yfinance download fails: `pip install --upgrade yfinance`
- If plots don't show: Check matplotlib backend settings
- For detailed setup help: See `SETUP_PREREQUISITES.md`

