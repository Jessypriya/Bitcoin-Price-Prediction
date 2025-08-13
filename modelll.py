# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import requests
import joblib

# Step 2: Fetch Bitcoin historical data from CoinGecko API
url = 'https://api.coingecko.com/api/v3/coins/bitcoin/market_chart'
params = {'vs_currency': 'usd', 'days': '365', 'interval': 'daily'}
response = requests.get(url, params=params)
data = response.json()

# Check if data is received correctly
if 'prices' not in data or 'total_volumes' not in data:
    raise ValueError("Data received from API is missing 'prices' or 'total_volumes'")

# Extracting price and volume data
prices = data['prices']
volumes = data['total_volumes']

# Convert to DataFrame
price_df = pd.DataFrame(prices, columns=['timestamp', 'price'])
volume_df = pd.DataFrame(volumes, columns=['timestamp', 'volume'])
df = pd.merge(price_df, volume_df, on='timestamp')
df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
df.set_index('Date', inplace=True)
df.drop('timestamp', axis=1, inplace=True)

# Create additional columns (Open, High, Low, Close) for consistency
df['Open'] = df['price']
df['High'] = df['price']
df['Low'] = df['price']
df['Close'] = df['price']
df = df[['Open', 'High', 'Low', 'Close', 'volume']]
df.rename(columns={'volume': 'Volume'}, inplace=True)

# Step 3: Feature Engineering

# 3.1 Moving Averages (MA) and Exponential Moving Averages (EMA)
df['MA_7'] = df['Close'].rolling(window=7).mean()  # 7-day MA
df['MA_30'] = df['Close'].rolling(window=30).mean()  # 30-day MA
df['EMA_7'] = df['Close'].ewm(span=7, adjust=False).mean()  # 7-day EMA
df['EMA_30'] = df['Close'].ewm(span=30, adjust=False).mean()  # 30-day EMA

# 3.2 Relative Strength Index (RSI)
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

df['RSI_14'] = calculate_rsi(df['Close'], 14)

# 3.3 Time-based features (Day of the Week, Month)
df['Day_of_Week'] = df.index.dayofweek
df['Month'] = df.index.month

# Step 4: Handling missing values due to feature generation
df.bfill(inplace=True)

# Optionally drop rows with NaN values
df.dropna(inplace=True)

# Step 5: Prepare data for training
X = df[['Open', 'High', 'Low', 'Volume', 'MA_7', 'MA_30', 'EMA_7', 'EMA_30', 'RSI_14', 'Day_of_Week', 'Month']]
y = df['Close']

# Step 6: Use TimeSeriesSplit for proper time-series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

# Step 7: Initialize Random Forest Regressor
rf_model = RandomForestRegressor(random_state=42)

# Initialize lists to store performance metrics for each fold
rf_mse_scores = []
rf_r2_scores = []

# Perform cross-validation
for train_index, test_index in tscv.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Fit the model
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)

    # Calculate performance metrics
    rf_mse_scores.append(mean_squared_error(y_test, rf_predictions))
    rf_r2_scores.append(r2_score(y_test, rf_predictions))

# Step 8: Performance Summary
print("\nRandom Forest Performance:")
print(f"Mean MSE: {np.mean(rf_mse_scores)}")
print(f"Mean R2 Score: {np.mean(rf_r2_scores)}")

# Save the trained Random Forest model
joblib.dump(rf_model, 'random_forest_model.pkl')

# Step 9: Predict Future Values for the Next 'n' Days
future_days = 30  # Predict for the next 30 days
last_date = df.index[-1]
future_dates = pd.date_range(last_date, periods=future_days + 1, freq='D')[1:]

# Create a DataFrame to hold future dates and features
future_df = pd.DataFrame(index=future_dates)

# Use the last known data to generate future feature values
future_df['Open'] = df['Open'].iloc[-1]
future_df['High'] = df['High'].iloc[-1]
future_df['Low'] = df['Low'].iloc[-1]
future_df['Volume'] = df['Volume'].iloc[-1]

# Calculate moving averages and RSI using the last data points
future_df['MA_7'] = df['Close'].rolling(window=7).mean().iloc[-1]
future_df['MA_30'] = df['Close'].rolling(window=30).mean().iloc[-1]
future_df['EMA_7'] = df['Close'].ewm(span=7, adjust=False).mean().iloc[-1]
future_df['EMA_30'] = df['Close'].ewm(span=30, adjust=False).mean().iloc[-1]
future_df['RSI_14'] = calculate_rsi(df['Close'], 14).iloc[-1]

# Add time-based features
future_df['Day_of_Week'] = future_df.index.dayofweek
future_df['Month'] = future_df.index.month

# Step 9.2: Make predictions using the Random Forest model
future_predictions = rf_model.predict(future_df)

# Step 10: Visualize or print the future predictions
# Create a DataFrame to hold predictions along with the dates
predicted_df = pd.DataFrame(future_predictions, index=future_df.index, columns=['Predicted Close Price'])

# Print the predictions
print(predicted_df)