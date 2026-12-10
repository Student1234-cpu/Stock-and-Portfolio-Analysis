# FIN 330 Final Project — Stock & Portfolio Dashboard

This folder contains a Streamlit application for the FIN 330 Data Analytics in Finance final project.

## Files

- `app.py` — complete Streamlit application with both required project sections.
- `requirements.txt` — Python packages needed to run the app.
- `README.md` — these setup and demonstration instructions.

## 1. Install Python

Install Python 3.10 or newer from https://www.python.org/downloads/.

During installation on Windows, check **Add Python to PATH**.

## 2. Open the project folder

Extract the ZIP file. Open the extracted `FIN330_Final_Project` folder in VS Code, or open a terminal/PowerShell window in that folder.

## 3. Create a virtual environment (recommended)

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Mac/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install the required packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 5. Run the app

```bash
python -m streamlit run app.py
```

Streamlit should open the dashboard in your browser. If it does not, copy the local URL shown in the terminal (usually http://localhost:8501) into your browser.

Keep the terminal open while demonstrating the app. To stop it, press `Ctrl+C`.

## 6. How to demonstrate Part 1

1. Select **Individual Stock Analysis** in the left sidebar.
2. Enter a ticker such as `AAPL`, `MSFT`, `TSLA`, or `NVDA`.
3. Click **Analyze Stock**.
4. Explain the current price, 20-day moving average, 50-day moving average, and trend.
5. Explain RSI: above 70 is overbought, below 30 is oversold, otherwise neutral.
6. Explain annualized volatility: above 40% is high, above 25% is medium, otherwise low.
7. Explain the educational Buy, Sell, or Hold signal and the charts.

## 7. How to demonstrate Part 2

1. Select **Portfolio Dashboard** in the left sidebar.
2. Enter five different stock tickers.
3. Enter five weights that add up to `1.00` (100%). The defaults are 20% each.
4. Keep `SPY` as the benchmark, or enter another benchmark ticker.
5. Set the annual risk-free rate. The default is 4%; change it if your instructor specifies a rate.
6. Click **Build Portfolio Dashboard**.
7. Explain total return, relative performance, annualized volatility, Sharpe ratio, and the portfolio-versus-benchmark chart.
8. Download the daily return CSV if you want a supporting data file.

## Calculation notes

- `yfinance` downloads daily **adjusted closing prices** (`auto_adjust=True`) for the requested six-month or one-year period.
- Moving averages are rolling 20-day and 50-day averages.
- RSI uses a 14-day exponentially weighted gain/loss calculation.
- Stock volatility is the rolling 20-day standard deviation of daily returns multiplied by the square root of 252.
- Portfolio daily returns are calculated as the weighted sum of the five stock daily returns. Weights are rebalanced to the entered target weights each day (constant-weight portfolio).
- Total return is calculated by compounding daily returns.
- Annualized volatility is daily-return standard deviation multiplied by the square root of 252.
- Sharpe ratio is calculated from daily portfolio or benchmark returns in excess of the daily equivalent of the entered annual risk-free rate, then annualized by the square root of 252.
- Portfolio and benchmark calculations use common trading dates.

## Important project notes

- The Buy/Sell/Hold rule is a simple, transparent classroom rule based on the rubric's trend and RSI categories. It is not a professional investment recommendation.
- The app requires an internet connection to retrieve Yahoo Finance data.
- Yahoo Finance data availability and ticker coverage can change. If a ticker fails, try a different valid ticker.
- The app is designed to be run locally for your class demonstration. Your professor may require a separate hosted/public Streamlit link; check the course instructions.
- Review the calculations and make sure you can explain them during your presentation. Do not submit or present code you have not reviewed.
