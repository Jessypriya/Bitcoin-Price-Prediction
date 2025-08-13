import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import requests
import joblib

# Load the pre-trained model
model = joblib.load('random_forest_model.pkl')

# Function to fetch Bitcoin historical data from CoinGecko API
def fetch_data():
    url = 'https://api.coingecko.com/api/v3/coins/bitcoin/market_chart'
    params = {'vs_currency': 'usd', 'days': '365', 'interval': 'daily'}
    response = requests.get(url, params=params)
    data = response.json()

    if 'prices' not in data or 'total_volumes' not in data:
        raise ValueError("Data received from API is missing 'prices' or 'total_volumes'")

    prices = data['prices']
    volumes = data['total_volumes']

    price_df = pd.DataFrame(prices, columns=['timestamp', 'price'])
    volume_df = pd.DataFrame(volumes, columns=['timestamp', 'volume'])
    df = pd.merge(price_df, volume_df, on='timestamp')
    df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('Date', inplace=True)
    df.drop('timestamp', axis=1, inplace=True)

    df['Open'] = df['price']
    df['High'] = df['price']
    df['Low'] = df['price']
    df['Close'] = df['price']
    df = df[['Open', 'High', 'Low', 'Close', 'volume']]
    df.rename(columns={'volume': 'Volume'}, inplace=True)

    return df

# Function to calculate RSI
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Function to perform feature engineering
def feature_engineering(df):
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['MA_30'] = df['Close'].rolling(window=30).mean()
    df['EMA_7'] = df['Close'].ewm(span=7, adjust=False).mean()
    df['EMA_30'] = df['Close'].ewm(span=30, adjust=False).mean()

    df['RSI_14'] = calculate_rsi(df['Close'], 14)

    df['Day_of_Week'] = df.index.dayofweek
    df['Month'] = df.index.month

    df.bfill(inplace=True)
    df.dropna(inplace=True)

    return df

# Function to predict future prices
def predict_future_prices(df, model, future_days=30):
    future_dates = pd.date_range(df.index[-1], periods=future_days + 1, freq='D')[1:]
    future_df = pd.DataFrame(index=future_dates)

    future_df['Open'] = df['Open'].iloc[-1]
    future_df['High'] = df['High'].iloc[-1]
    future_df['Low'] = df['Low'].iloc[-1]
    future_df['Volume'] = df['Volume'].iloc[-1]

    future_df['MA_7'] = df['Close'].rolling(window=7).mean().iloc[-1]
    future_df['MA_30'] = df['Close'].rolling(window=30).mean().iloc[-1]
    future_df['EMA_7'] = df['Close'].ewm(span=7, adjust=False).mean().iloc[-1]
    future_df['EMA_30'] = df['Close'].ewm(span=30, adjust=False).mean().iloc[-1]
    future_df['RSI_14'] = calculate_rsi(df['Close'], 14).iloc[-1]

    future_df['Day_of_Week'] = future_df.index.dayofweek
    future_df['Month'] = future_df.index.month

    future_predictions = model.predict(future_df)

    predicted_df = pd.DataFrame(future_predictions, index=future_df.index, columns=['Predicted Close Price'])

    return predicted_df

# Streamlit UI setup
st.title('Bitcoin Price Prediction using Random Forest')

# Fetch and display data
st.sidebar.header('Bitcoin Data')
df = fetch_data()
df = feature_engineering(df)

st.write("### Historical Bitcoin Prices and Features")
st.dataframe(df.tail())

# Cross-validation and Model Performance
st.sidebar.header('Model Performance')
tscv = TimeSeriesSplit(n_splits=5)
rf_mse_scores = []
rf_r2_scores = []

X = df[['Open', 'High', 'Low', 'Volume', 'MA_7', 'MA_30', 'EMA_7', 'EMA_30', 'RSI_14', 'Day_of_Week', 'Month']]
y = df['Close']

for train_index, test_index in tscv.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    rf_mse_scores.append(mean_squared_error(y_test, predictions))
    rf_r2_scores.append(r2_score(y_test, predictions))

mean_mse = np.mean(rf_mse_scores)
mean_r2 = np.mean(rf_r2_scores)

st.write(f"Mean MSE: {mean_mse}")
st.write(f"Mean R2 Score: {mean_r2}")

# Predict future values
st.sidebar.header('Future Prediction Settings')
future_days = st.sidebar.slider('Days to Predict', min_value=1, max_value=365, value=30)

predicted_df = predict_future_prices(df, model, future_days)

st.write(f"### Predicted Bitcoin Prices for the Next {future_days} Days")
st.dataframe(predicted_df)

# Optional: Save predictions to CSV
if st.button('Download Predictions as CSV'):
    predicted_df.to_csv('predicted_bitcoin_prices.csv')
    st.write("File has been saved as 'predicted_bitcoin_prices.csv'.")