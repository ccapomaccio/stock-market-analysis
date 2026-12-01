# Historical Stock Market Performance Analysis
Caden Capomaccio

## Overview

As someone who is very interested in the financial markets and
investing - I wanted to explore how stock market data can be used to
understand investments, risk, and market trends. This project shows the
historical stock market performanbce across five publicly traded
companies: Apple, Microsoft, Nvidia, Amazon, and JPMorgan Chase. The
objective is to use what I’ve learned in data wrangling and
visualization techniques in Python to analyze historical stock prices,
daily returns, trading volume, and volatility from 2015-2025.

## Data Wrangling - Combining Data and Importing Data

The five stock datasets are imported using pandas. A ticker column is
then added to identify each company before combining the datasets into a
single DataFrame.

``` python
import pandas as pd
import matplotlib.pyplot as plt
stocks = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM"]
stock_data = []
for stock in stocks:
    df = pd.read_csv(f"data/{stock}.csv")
    df["Ticker"] = stock
    stock_data.append(df)
combined_data = pd.concat(stock_data, ignore_index = True)
combined_data.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Date       | Close     | High      | Low       | Open      | Volume    | Ticker |
|-----|------------|-----------|-----------|-----------|-----------|-----------|--------|
| 0   | 2015-01-02 | 24.153404 | 24.619550 | 23.715978 | 24.608503 | 212818400 | AAPL   |
| 1   | 2015-01-05 | 23.472965 | 24.003178 | 23.287392 | 23.923646 | 257142000 | AAPL   |
| 2   | 2015-01-06 | 23.475178 | 23.733656 | 23.115074 | 23.537036 | 263188400 | AAPL   |
| 3   | 2015-01-07 | 23.804354 | 23.903768 | 23.572385 | 23.682846 | 160423600 | AAPL   |
| 4   | 2015-01-08 | 24.718964 | 24.776404 | 24.014222 | 24.131312 | 237458000 | AAPL   |

</div>

\#Before conducting the analysis portion, I want to find the dimensions,
data types, missing values, and the number of observations for each
company.

``` python
print("Dataset dimensions:")
print(combined_data.shape)
print("\nData types:")
print(combined_data.dtypes)
print("\nMissing values:")
print(combined_data.isnull().sum())
print("\nObservations per company:")
print(combined_data["Ticker"].value_counts())
print("\nDuplicate rows:")
print(combined_data.duplicated().sum())
```

    Dataset dimensions:
    (13830, 7)

    Data types:
    Date          str
    Close     float64
    High      float64
    Low       float64
    Open      float64
    Volume      int64
    Ticker        str
    dtype: object

    Missing values:
    Date      0
    Close     0
    High      0
    Low       0
    Open      0
    Volume    0
    Ticker    0
    dtype: int64

    Observations per company:
    Ticker
    AAPL    2766
    MSFT    2766
    NVDA    2766
    AMZN    2766
    JPM     2766
    Name: count, dtype: int64

    Duplicate rows:
    0

## Data Cleaning

I will convert the Date column to a datetime format, sort the
observations by company and data, and then create additional variables
to analyze stock performance.

``` python
combined_data["Date"] = pd.to_datetime(combined_data["Date"])
combined_data = combined_data.sort_values(["Ticker", "Date"])
combined_data["Year"] = combined_data["Date"].dt.year
combined_data["Month"] = combined_data["Date"].dt.month
combined_data["Daily_Return"] = combined_data.groupby("Ticker")["Close"].pct_change() * 100
combined_data["Daily_Range"] = combined_data["High"] - combined_data["Low"]
combined_data.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Date | Close | High | Low | Open | Volume | Ticker | Year | Month | Daily_Return | Daily_Range |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 2015-01-02 | 24.153404 | 24.619550 | 23.715978 | 24.608503 | 212818400 | AAPL | 2015 | 1 | NaN | 0.903572 |
| 1 | 2015-01-05 | 23.472965 | 24.003178 | 23.287392 | 23.923646 | 257142000 | AAPL | 2015 | 1 | -2.817156 | 0.715787 |
| 2 | 2015-01-06 | 23.475178 | 23.733656 | 23.115074 | 23.537036 | 263188400 | AAPL | 2015 | 1 | 0.009426 | 0.618582 |
| 3 | 2015-01-07 | 23.804354 | 23.903768 | 23.572385 | 23.682846 | 160423600 | AAPL | 2015 | 1 | 1.402230 | 0.331383 |
| 4 | 2015-01-08 | 24.718964 | 24.776404 | 24.014222 | 24.131312 | 237458000 | AAPL | 2015 | 1 | 3.842196 | 0.762182 |

</div>

## Exploratory Data Analysis

``` python
summary = combined_data.groupby("Ticker").agg(
    Average_Daily_Return = ("Daily_Return", "mean"),
    Volatility = ("Daily_Return", "std"),
    Average_Volume = ("Volume", "mean"),
    Highest_Price=("Close", "max"),
    Lowest_Price = ("Close", "min")
)
summary.round(3)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Average_Daily_Return | Volatility | Average_Volume | Highest_Price | Lowest_Price |
|----|----|----|----|----|----|
| Ticker |  |  |  |  |  |
| AAPL | 0.104 | 1.817 | 1.113994e+08 | 285.196 | 20.533 |
| AMZN | 0.119 | 2.074 | 7.327933e+07 | 254.000 | 14.347 |
| JPM | 0.084 | 1.710 | 1.352966e+07 | 322.950 | 39.889 |
| MSFT | 0.105 | 1.694 | 2.827508e+07 | 536.610 | 34.154 |
| NVDA | 0.262 | 3.067 | 4.453177e+08 | 206.545 | 0.458 |

</div>

## Data Visualization

\#I will create four visualizations to compare the five stocks:
Cumulative investment returns, average daily returns, stock volatility,
and then the correlation between stock returns.

## Nvidia outperformed the other four companies between 2015-2025. The inital investment of \$100 in Nvidia grew to about \$39,000 by the end of 2025. Although the other companies also experienced some growth, Nvidias increase demonstrates its exceptional historical performance.

``` python
combined_data["Investment_Value"] = combined_data.groupby("Ticker")["Close"].transform(lambda x: x/x.iloc[0] * 100)
plt.figure(figsize=(12,6))
for stock in stocks:
    df = combined_data[combined_data["Ticker"] == stock]
    plt.plot(df["Date"], df["Investment_Value"], label = stock)
plt.title("Growth of a $100 Investment (2015-2025)")
plt.xlabel("Year")
plt.ylabel("Investment Value ($)")
plt.legend()
plt.grid(alpha = 0.3)
plt.show()
```

![](README_files/figure-commonmark/cell-6-output-1.png)

## Nvidia also had the highest average daily return at about 0.26%, followed by Amazon at 0.12%. Microsoft and Apple had similar average daily returns about 0.10% while JPMOrgan had the lowest at about 0.08%. This shows us that Nvidia has the strongest performance relative to the other companies.

``` python
summary["Average_Daily_Return"].sort_values(ascending=False).plot(
    kind = "bar",
    figsize = (10, 5),
    color = "steelblue"
)
plt.title("Average Daily Return by Company")
plt.xlabel("Company")
plt.ylabel("Average Daily Return (%)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha = 0.3)
plt.show
```

![](README_files/figure-commonmark/cell-7-output-1.png)

## Nvidia also experienced the highest daily volatility at about 3.07%, followed up by Amazon at 2.08% and Apple at 1.82%. JPMorgan and Microsoft experienced the lowest volatility at about 1.70%. This shows us that there is a severe risk to return tradeoff - as Nvidia had the highest historical returns but they also experienced the greatest daily fluctuations.

``` python
summary["Volatility"].sort_values(ascending = False).plot(
    kind = "bar",
    figsize = (10, 5),
    color = "indianred"
)
plt.title("Daily Stock Volatility by Company")
plt.xlabel("Company")
plt.ylabel("Standard Deviation of Daily Returns (%)")
plt.xticks(rotation = 0)
plt.grid(axis = 'y', alpha = 0.3)
plt.show()
```

![](README_files/figure-commonmark/cell-8-output-1.png)

## This scatterplot shows a positive relationship between risk and return with all five companies. Nvidia generated the highest average daily return but also experienced the highest volatility. Microsoft and Apple had similar returns but Microsoft experienced slightly lower volatility. This shows us the importance of considering both risk and return when evaluating investments.

``` python
plt.scatter(summary["Volatility"], summary["Average_Daily_Return"])

for stock in summary.index:
    plt.text(summary.loc[stock, "Volatility"],
             summary.loc[stock, "Average_Daily_Return"], stock)

plt.title("Risk vs. Return by Company")
plt.xlabel("Daily Volatility (%)")
plt.ylabel("Average Daily Return (%)")
plt.show()
```

![](README_files/figure-commonmark/cell-9-output-1.png)

## Conclusion:

- This project used 13,830 historical stock market observations across
  five publicly traded companies from 2015-2025. I was able to combine
  multiple datasets, inspect and clean the data, create new variables,
  and create four visualizations to compare different stock
  performances.
- The results were clear that Nvidia generated the highest cumulative
  and average daily returns but also experienced the highest volatility.
  Microsoft showed pretty strong returns with lower volatility compared
  to the rest of the other companies. Overall, this project showed the
  importance of evaluating both risk and return when making investment
  decisions. However, historical performance does not tell the whole
  story so don’t buy shares just based solely on historical performance!
  This project allowed me to apply the data wrangling and visualization
  techniques that I learned throughout the semester to a real world
  financial dataset.
