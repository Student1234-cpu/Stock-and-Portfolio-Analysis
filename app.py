"""
FIN 330 - Data Analytics in Finance
Stock Trend Analysis and Portfolio Performance Dashboard

Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from datetime import date

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="FIN 330 | Stock & Portfolio Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 FIN 330 | Stock & Portfolio Analytics")
st.caption("Stock trend analysis, technical indicators, and portfolio performance")

TRADING_DAYS = 252


# -----------------------------
# Data download functions
# -----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def download_stock_data(ticker, period):
    """Download adjusted daily closing prices for one ticker."""
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if data.empty:
        raise ValueError(f"No price data was returned for {ticker}.")

    # Recent yfinance versions can return MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close_data = data.xs("Close", axis=1, level=0)
            if isinstance(close_data, pd.DataFrame):
                close = close_data.iloc[:, 0]
            else:
                close = close_data
        else:
            raise ValueError("The downloaded data did not contain closing prices.")
    else:
        if "Close" not in data.columns:
            raise ValueError("The downloaded data did not contain a Close column.")
        close = data["Close"]

    close = pd.to_numeric(close, errors="coerce").dropna()
    close.index = pd.to_datetime(close.index)
    return close.rename(ticker.upper())


@st.cache_data(ttl=3600, show_spinner=False)
def download_multiple_prices(tickers, period):
    """Download adjusted closing prices for a group of tickers."""
    data = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True
    )

    if data.empty:
        raise ValueError("Yahoo Finance did not return any price data.")

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" not in data.columns.get_level_values(0):
            raise ValueError("Closing prices were not found in the downloaded data.")
        prices = data.xs("Close", axis=1, level=0)
    else:
        # This handles the case where only one ticker was downloaded.
        if "Close" not in data.columns:
            raise ValueError("Closing prices were not found in the downloaded data.")
        prices = data[["Close"]]
        prices.columns = [tickers[0]]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.copy()
    prices.columns = [str(c).upper() for c in prices.columns]
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(how="all").sort_index()
    return prices


# -----------------------------
# Individual stock calculations
# -----------------------------
def calculate_rsi(prices, window=14):
    """Calculate RSI using exponentially weighted average gains/losses."""
    change = prices.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / window, min_periods=window, adjust=False
    ).mean()
    average_loss = losses.ewm(
        alpha=1 / window, min_periods=window, adjust=False
    ).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))

    # Handle periods with gains but no losses.
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    return rsi


def analyze_stock(prices):
    """Calculate the indicators required by Part 1."""
    result = pd.DataFrame(index=prices.index)
    result["Close"] = prices
    result["20-Day MA"] = prices.rolling(20).mean()
    result["50-Day MA"] = prices.rolling(50).mean()
    result["RSI (14)"] = calculate_rsi(prices, 14)

    daily_returns = prices.pct_change()
    result["Daily Return"] = daily_returns
    result["20-Day Annualized Volatility"] = (
        daily_returns.rolling(20).std() * np.sqrt(TRADING_DAYS)
    )
    return result


def classify_stock(latest):
    """Apply the exact trend, RSI, and volatility thresholds in the rubric."""
    current = latest["Close"]
    ma20 = latest["20-Day MA"]
    ma50 = latest["50-Day MA"]
    rsi = latest["RSI (14)"]
    volatility = latest["20-Day Annualized Volatility"]

    if pd.isna(ma20) or pd.isna(ma50) or pd.isna(rsi) or pd.isna(volatility):
        raise ValueError("Not enough price history to calculate all indicators.")

    if current > ma20 > ma50:
        trend = "Strong Uptrend"
    elif current < ma20 < ma50:
        trend = "Strong Downtrend"
    else:
        trend = "Mixed Trend"

    if rsi > 70:
        momentum = "Overbought"
    elif rsi < 30:
        momentum = "Oversold"
    else:
        momentum = "Neutral"

    if volatility > 0.40:
        risk = "High"
    elif volatility > 0.25:
        risk = "Medium"
    else:
        risk = "Low"

    # Simple, transparent educational rule combining trend and momentum.
    if trend == "Strong Uptrend" and rsi < 70:
        recommendation = "Buy"
        reason = "The price is above both moving averages and RSI is not overbought."
    elif trend == "Strong Downtrend" or (rsi > 70 and trend != "Strong Uptrend"):
        recommendation = "Sell"
        reason = "The trend is weak or momentum is overbought without a strong uptrend."
    else:
        recommendation = "Hold"
        reason = "The indicators are mixed, so they do not show a clear buy or sell signal."

    return trend, momentum, risk, recommendation, reason


# -----------------------------
# Portfolio calculations
# -----------------------------
def calculate_portfolio_metrics(prices, weights, benchmark, annual_risk_free_rate):
    """Calculate daily returns, total returns, volatility, and Sharpe ratios."""
    returns = prices.pct_change().dropna(how="all")
    returns = returns.dropna(axis=1, how="all")

    missing = [ticker for ticker in weights if ticker not in returns.columns]
    if missing:
        raise ValueError("Missing price history for: " + ", ".join(missing))

    # Use common trading dates so portfolio and benchmark are comparable.
    all_columns = list(weights.keys()) + [benchmark]
    aligned = returns[all_columns].dropna()

    if aligned.empty:
        raise ValueError("There are not enough common daily observations.")

    weight_series = pd.Series(weights, dtype=float)
    weight_series = weight_series / weight_series.sum()

    stock_returns = aligned[list(weights.keys())]
    portfolio_daily = stock_returns.dot(weight_series)
    benchmark_daily = aligned[benchmark]

    rf_daily = (1 + annual_risk_free_rate) ** (1 / TRADING_DAYS) - 1

    portfolio_total = (1 + portfolio_daily).prod() - 1
    benchmark_total = (1 + benchmark_daily).prod() - 1

    portfolio_vol = portfolio_daily.std() * np.sqrt(TRADING_DAYS)
    benchmark_vol = benchmark_daily.std() * np.sqrt(TRADING_DAYS)

    portfolio_std = portfolio_daily.std()
    benchmark_std = benchmark_daily.std()

    portfolio_sharpe = (
        ((portfolio_daily - rf_daily).mean() / portfolio_std) * np.sqrt(TRADING_DAYS)
        if portfolio_std and not np.isnan(portfolio_std) else np.nan
    )
    benchmark_sharpe = (
        ((benchmark_daily - rf_daily).mean() / benchmark_std) * np.sqrt(TRADING_DAYS)
        if benchmark_std and not np.isnan(benchmark_std) else np.nan
    )

    daily = pd.DataFrame({
        "Portfolio": portfolio_daily,
        "Benchmark": benchmark_daily
    })

    growth = (1 + daily).cumprod()
    growth = growth / growth.iloc[0] * 100

    stock_total_returns = (1 + stock_returns).prod() - 1

    metrics = {
        "portfolio_total": portfolio_total,
        "benchmark_total": benchmark_total,
        "relative_return": portfolio_total - benchmark_total,
        "portfolio_vol": portfolio_vol,
        "benchmark_vol": benchmark_vol,
        "portfolio_sharpe": portfolio_sharpe,
        "benchmark_sharpe": benchmark_sharpe,
        "stock_total_returns": stock_total_returns,
        "daily_returns": daily,
        "growth": growth,
        "aligned_prices": prices.loc[aligned.index, all_columns],
        "observations": len(aligned)
    }
    return metrics


def percent(value):
    return f"{value:.2%}" if pd.notna(value) else "N/A"


def metric_interpretation(portfolio_return, benchmark_return, portfolio_vol,
                          benchmark_vol, portfolio_sharpe, benchmark_sharpe):
    return_text = (
        "The portfolio outperformed the benchmark."
        if portfolio_return > benchmark_return
        else "The portfolio underperformed the benchmark."
        if portfolio_return < benchmark_return
        else "The portfolio matched the benchmark."
    )
    risk_text = (
        "The portfolio was more volatile (riskier) than the benchmark."
        if portfolio_vol > benchmark_vol
        else "The portfolio was less volatile than the benchmark."
        if portfolio_vol < benchmark_vol
        else "The portfolio had the same volatility as the benchmark."
    )

    if pd.notna(portfolio_sharpe) and pd.notna(benchmark_sharpe):
        sharpe_text = (
            "The portfolio had a higher Sharpe ratio, indicating stronger return per unit of risk."
            if portfolio_sharpe > benchmark_sharpe
            else "The portfolio had a lower Sharpe ratio, indicating weaker return per unit of risk."
            if portfolio_sharpe < benchmark_sharpe
            else "The portfolio and benchmark had equal Sharpe ratios."
        )
    else:
        sharpe_text = "The Sharpe ratio could not be calculated from the available data."

    return return_text, risk_text, sharpe_text


# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.header("Dashboard Navigation")
section = st.sidebar.radio(
    "Choose an analysis:",
    ["Individual Stock Analysis", "Portfolio Dashboard"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Data source: Yahoo Finance via yfinance")
st.sidebar.caption("Market data may be delayed or revised.")


# -----------------------------
# PART 1: Individual stock analysis
# -----------------------------
if section == "Individual Stock Analysis":
    st.header("Part 1: Individual Stock Analysis")
    st.write(
        "Analyze six months of daily adjusted closing prices using moving averages, "
        "RSI, and annualized volatility."
    )

    ticker = st.text_input("Enter a stock ticker", value="AAPL").strip().upper()

    if st.button("Analyze Stock", type="primary"):
        if not ticker:
            st.error("Please enter a stock ticker.")
        else:
            try:
                with st.spinner(f"Downloading six months of data for {ticker}..."):
                    prices = download_stock_data(ticker, "6mo")
                    analysis = analyze_stock(prices)
                    latest = analysis.dropna().iloc[-1]
                    trend, momentum, risk, recommendation, reason = classify_stock(latest)

                st.subheader(f"{ticker} Analysis Results")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current Price", f"${latest['Close']:,.2f}")
                c2.metric("20-Day MA", f"${latest['20-Day MA']:,.2f}")
                c3.metric("50-Day MA", f"${latest['50-Day MA']:,.2f}")
                c4.metric("14-Day RSI", f"{latest['RSI (14)']:.2f}")

                c5, c6, c7 = st.columns(3)
                c5.metric("20-Day Annualized Volatility",
                          percent(latest["20-Day Annualized Volatility"]))
                c6.metric("Trend", trend)
                c7.metric("Momentum", momentum)

                st.markdown("### Trading Signal")
                st.metric("Educational Recommendation", recommendation)
                st.write(reason)
                st.write(f"**Volatility risk classification:** {risk}")

                if recommendation == "Buy":
                    st.success("The indicator rules produce a Buy signal.")
                elif recommendation == "Sell":
                    st.warning("The indicator rules produce a Sell signal.")
                else:
                    st.info("The indicator rules produce a Hold signal.")

                st.markdown("### Closing Price and Moving Averages")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["Close"],
                                         name="Closing Price", line=dict(width=2)))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["20-Day MA"],
                                         name="20-Day MA"))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["50-Day MA"],
                                         name="50-Day MA"))
                fig.update_layout(
                    xaxis_title="Date", yaxis_title="Adjusted Closing Price ($)",
                    hovermode="x unified", legend_title="Series"
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("### RSI (14)")
                rsi_fig = go.Figure()
                rsi_fig.add_trace(go.Scatter(
                    x=analysis.index, y=analysis["RSI (14)"], name="RSI"
                ))
                rsi_fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought (70)")
                rsi_fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold (30)")
                rsi_fig.update_layout(xaxis_title="Date", yaxis_title="RSI", yaxis_range=[0, 100])
                st.plotly_chart(rsi_fig, use_container_width=True)

                st.markdown("### Volatility")
                vol_fig = go.Figure()
                vol_fig.add_trace(go.Scatter(
                    x=analysis.index,
                    y=analysis["20-Day Annualized Volatility"] * 100,
                    name="20-Day Annualized Volatility"
                ))
                vol_fig.add_hline(y=25, line_dash="dash", annotation_text="Medium risk threshold")
                vol_fig.add_hline(y=40, line_dash="dash", annotation_text="High risk threshold")
                vol_fig.update_layout(xaxis_title="Date", yaxis_title="Annualized Volatility (%)")
                st.plotly_chart(vol_fig, use_container_width=True)

                st.markdown("### Interpretation")
                st.write(
                    f"{ticker} is currently classified as a **{trend.lower()}**. "
                    f"Its RSI is **{latest['RSI (14)']:.2f}**, which is classified as "
                    f"**{momentum.lower()}**. Its 20-day annualized volatility is "
                    f"**{percent(latest['20-Day Annualized Volatility'])}**, indicating "
                    f"**{risk.lower()} risk** under the project's thresholds. "
                    f"The combined indicator rule gives a **{recommendation}** signal. "
                    "These are simplified educational indicators, not a guarantee of future performance."
                )

                with st.expander("View the latest data table"):
                    st.dataframe(analysis.tail(15).style.format({
                        "Close": "${:,.2f}",
                        "20-Day MA": "${:,.2f}",
                        "50-Day MA": "${:,.2f}",
                        "RSI (14)": "{:.2f}",
                        "Daily Return": "{:.2%}",
                        "20-Day Annualized Volatility": "{:.2%}"
                    }), use_container_width=True)

                csv = analysis.to_csv().encode("utf-8")
                st.download_button(
                    "Download stock analysis CSV",
                    data=csv,
                    file_name=f"{ticker}_stock_analysis.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Unable to analyze {ticker}: {error}")
                st.caption("Check the ticker symbol and your internet connection.")


# -----------------------------
# PART 2: Portfolio dashboard
# -----------------------------
else:
    st.header("Part 2: Portfolio Performance Dashboard")
    st.write(
        "Build a five-stock portfolio, assign weights totaling 100%, and compare "
        "its one-year performance with a market benchmark."
    )

    st.sidebar.subheader("Portfolio Inputs")
    default_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
    default_weights = [0.20, 0.20, 0.20, 0.20, 0.20]

    tickers = []
    weights = {}
    for i in range(5):
        ticker_value = st.sidebar.text_input(
            f"Stock {i + 1} ticker", value=default_tickers[i], key=f"ticker_{i}"
        ).strip().upper()
        weight_value = st.sidebar.number_input(
            f"Stock {i + 1} weight", min_value=0.0, max_value=1.0,
            value=default_weights[i], step=0.05, format="%.2f",
            key=f"weight_{i}"
        )
        tickers.append(ticker_value)
        if ticker_value:
            weights[ticker_value] = weight_value

    benchmark = st.sidebar.text_input("Benchmark ticker", value="SPY").strip().upper()
    risk_free_rate = st.sidebar.number_input(
        "Annual risk-free rate (%)", min_value=0.0, max_value=25.0,
        value=4.0, step=0.25
    ) / 100

    total_weight = sum(weights.values())
    st.write("**Selected portfolio:** " + ", ".join(tickers))
    st.write(f"**Total portfolio weight:** {total_weight:.2%}")

    if len(set(tickers)) != 5 or any(not t for t in tickers):
        st.warning("Enter five different, nonblank stock tickers.")
    elif not benchmark:
        st.warning("Enter a benchmark ticker.")
    elif benchmark in tickers:
        st.warning("The benchmark should be different from the five portfolio stocks.")
    elif not np.isclose(total_weight, 1.0, atol=0.0001):
        st.warning("Your five weights must add up to exactly 100% before analysis.")
    else:
        st.caption("Default example portfolio: 20% each in AAPL, MSFT, NVDA, AMZN, and GOOGL.")

        if st.button("Build Portfolio Dashboard", type="primary"):
            try:
                with st.spinner("Downloading one year of stock and benchmark data..."):
                    all_tickers = tickers + [benchmark]
                    prices = download_multiple_prices(all_tickers, "1y")

                    missing = [t for t in all_tickers if t not in prices.columns]
                    if missing:
                        raise ValueError("No data found for: " + ", ".join(missing))

                    # Remove dates where any selected asset has no closing price.
                    prices = prices[all_tickers].dropna()

                    if len(prices) < 30:
                        raise ValueError("Not enough common daily price observations.")

                    metrics = calculate_portfolio_metrics(
                        prices, weights, benchmark, risk_free_rate
                    )

                st.subheader("Portfolio Performance Summary")
                m1, m2, m3 = st.columns(3)
                m1.metric("Portfolio Total Return", percent(metrics["portfolio_total"]))
                m2.metric("Benchmark Total Return", percent(metrics["benchmark_total"]))
                m3.metric(
                    "Relative Performance",
                    percent(metrics["relative_return"]),
                    delta=percent(metrics["relative_return"])
                )

                m4, m5, m6 = st.columns(3)
                m4.metric("Portfolio Annualized Volatility", percent(metrics["portfolio_vol"]))
                m5.metric("Benchmark Annualized Volatility", percent(metrics["benchmark_vol"]))
                m6.metric("Portfolio Sharpe Ratio", f"{metrics['portfolio_sharpe']:.2f}"
                          if pd.notna(metrics["portfolio_sharpe"]) else "N/A")

                st.markdown("### Portfolio vs. Benchmark Growth")
                growth_fig = go.Figure()
                growth_fig.add_trace(go.Scatter(
                    x=metrics["growth"].index,
                    y=metrics["growth"]["Portfolio"],
                    name="Portfolio"
                ))
                growth_fig.add_trace(go.Scatter(
                    x=metrics["growth"].index,
                    y=metrics["growth"]["Benchmark"],
                    name=f"Benchmark ({benchmark})"
                ))
                growth_fig.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Growth of $100 (starting value)",
                    hovermode="x unified"
                )
                st.plotly_chart(growth_fig, use_container_width=True)

                st.markdown("### Individual Stock Total Returns")
                stock_table = pd.DataFrame({
                    "Ticker": metrics["stock_total_returns"].index,
                    "Portfolio Weight": [weights[t] for t in metrics["stock_total_returns"].index],
                    "Total Return": metrics["stock_total_returns"].values
                })
                st.dataframe(
                    stock_table.style.format({
                        "Portfolio Weight": "{:.2%}",
                        "Total Return": "{:.2%}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### Portfolio and Benchmark Risk-Adjusted Comparison")
                comparison = pd.DataFrame({
                    "Metric": ["Total Return", "Annualized Volatility", "Sharpe Ratio"],
                    "Portfolio": [
                        percent(metrics["portfolio_total"]),
                        percent(metrics["portfolio_vol"]),
                        f"{metrics['portfolio_sharpe']:.2f}" if pd.notna(metrics["portfolio_sharpe"]) else "N/A"
                    ],
                    f"Benchmark ({benchmark})": [
                        percent(metrics["benchmark_total"]),
                        percent(metrics["benchmark_vol"]),
                        f"{metrics['benchmark_sharpe']:.2f}" if pd.notna(metrics["benchmark_sharpe"]) else "N/A"
                    ]
                })
                st.dataframe(comparison, use_container_width=True, hide_index=True)
                st.caption("Returns and volatility are percentages. Sharpe ratios are unitless.")

                st.markdown("### Daily Returns")
                daily_fig = go.Figure()
                daily_fig.add_trace(go.Scatter(
                    x=metrics["daily_returns"].index,
                    y=metrics["daily_returns"]["Portfolio"] * 100,
                    name="Portfolio Daily Return"
                ))
                daily_fig.add_trace(go.Scatter(
                    x=metrics["daily_returns"].index,
                    y=metrics["daily_returns"]["Benchmark"] * 100,
                    name="Benchmark Daily Return"
                ))
                daily_fig.update_layout(
                    xaxis_title="Date", yaxis_title="Daily Return (%)",
                    hovermode="x unified"
                )
                st.plotly_chart(daily_fig, use_container_width=True)

                return_text, risk_text, sharpe_text = metric_interpretation(
                    metrics["portfolio_total"],
                    metrics["benchmark_total"],
                    metrics["portfolio_vol"],
                    metrics["benchmark_vol"],
                    metrics["portfolio_sharpe"],
                    metrics["benchmark_sharpe"]
                )

                st.markdown("### Financial Interpretation")
                st.write(return_text)
                st.write(risk_text)
                st.write(sharpe_text)
                if metrics["relative_return"] > 0:
                    st.write(
                        f"The portfolio outperformed the benchmark by "
                        f"{percent(metrics['relative_return'])} over the same date range."
                    )
                elif metrics["relative_return"] < 0:
                    st.write(
                        f"The portfolio underperformed the benchmark by "
                        f"{percent(abs(metrics['relative_return']))} over the same date range."
                    )
                else:
                    st.write("The portfolio and benchmark had the same total return.")
                st.write(
                    f"The analysis used {metrics['observations']} common daily return observations. "
                    f"The annual risk-free rate entered was {risk_free_rate:.2%}."
                )

                st.markdown("### Portfolio Daily Return Data")
                daily_export = metrics["daily_returns"].copy()
                st.dataframe(
                    daily_export.tail(15).style.format("{:.2%}"),
                    use_container_width=True
                )

                export = metrics["daily_returns"].copy()
                export["Portfolio Growth Index"] = metrics["growth"]["Portfolio"]
                export["Benchmark Growth Index"] = metrics["growth"]["Benchmark"]
                st.download_button(
                    "Download portfolio daily returns CSV",
                    data=export.to_csv().encode("utf-8"),
                    file_name="FIN330_portfolio_daily_returns.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Unable to build the portfolio dashboard: {error}")
                st.caption(
                    "Check that all tickers are valid, your weights total 100%, "
                    "and your internet connection is working."
                )

st.markdown("---")
st.caption(
    "FIN 330 educational project. This dashboard is for learning and analysis only, "
    "not personalized investment advice. Historical performance does not guarantee future results."
)
