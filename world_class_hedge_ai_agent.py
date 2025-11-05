# world_class_hedge_ai_agent.py

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from flask import Flask, request, jsonify

# ===============================
# 0️⃣ Render port setup
# ===============================
app = Flask(__name__)
PORT = int(os.environ.get("PORT", 10000))

# ===============================
# 1️⃣ CSV LOADING
# ===============================
def load_csvs(upload_folder="csv_uploads"):
    csv_files = {
        "1min": "XAUUSD_1min.csv",
        "15min": "XAUUSD_15min.csv",
        "1h": "XAUUSD_1h.csv",
        "1d": "XAUUSD_1d.csv",
        "1w": "XAUUSD_1w.csv",
        "1M": "XAUUSD_1M.csv"
    }
    dfs = {}
    for tf, file in csv_files.items():
        path = os.path.join(upload_folder, file)
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["timestamp"])
            df.sort_values("timestamp", inplace=True)
            dfs[tf] = df
            print(f"{tf} loaded: {len(df)} rows")
    return dfs

# ===============================
# 2️⃣ TECHNICAL & AI FEATURE ENGINEERING
# ===============================
def add_technical_indicators(df):
    df['return'] = df['close'].pct_change()
    df['sma_10'] = df['close'].rolling(10).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['rsi'] = 100 - (100 / (1 + df['return'].rolling(14).mean() / df['return'].rolling(14).std()))
    df['atr'] = df['high'].rolling(14).max() - df['low'].rolling(14).min()
    df['momentum'] = df['close'] - df['close'].shift(10)
    df.fillna(0, inplace=True)
    return df

def merge_timeframes(dfs):
    # Merge multi-timeframe data (1h with daily example)
    df_hourly = dfs['1h']
    df_daily = dfs['1d'].set_index('timestamp').resample('1H').ffill().reset_index()
    merged_df = df_hourly.merge(df_daily, on='timestamp', suffixes=('_1h','_1d'))
    return merged_df

# ===============================
# 3️⃣ TRANSFORMER + LSTM DATASET
# ===============================
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_len=10):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        return self.X[idx:idx+self.seq_len], self.y[idx+self.seq_len]

class TransformerModel(nn.Module):
    def __init__(self, feature_size, num_heads=2, num_layers=1):
        super().__init__()
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=feature_size, nhead=num_heads)
        self.transformer = nn.TransformerEncoder(self.transformer_layer, num_layers=num_layers)
        self.fc = nn.Linear(feature_size, 2)

    def forward(self, x):
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x[-1]
        x = self.fc(x)
        return x

class LSTMModel(nn.Module):
    def __init__(self, feature_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feature_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):
        out,_ = self.lstm(x)
        out = self.fc(out[:,-1,:])
        return out

# ===============================
# 4️⃣ ENSEMBLE + RL SIGNAL GENERATION
# ===============================
def ensemble_signal(gb_model, transformer_model, lstm_model, X_scaled, seq_len=10):
    # Gradient Boosting
    gb_prob = gb_model.predict_proba(X_scaled[-1:].reshape(1,-1))[:,1][0]

    # Transformer
    transformer_model.eval()
    with torch.no_grad():
        ts_input = torch.tensor(X_scaled[-seq_len:], dtype=torch.float32).unsqueeze(0)
        transformer_prob = torch.softmax(transformer_model(ts_input), dim=1)[0,1].item()

    # LSTM
    lstm_model.eval()
    with torch.no_grad():
        lstm_input = torch.tensor(X_scaled[-seq_len:], dtype=torch.float32).unsqueeze(0)
        lstm_prob = torch.softmax(lstm_model(lstm_input), dim=1)[0,1].item()

    # Weighted ensemble
    combined_prob = (gb_prob*0.3 + transformer_prob*0.35 + lstm_prob*0.35)

    if combined_prob > 0.55:
        return "BUY", combined_prob
    elif combined_prob < 0.45:
        return "SELL", 1-combined_prob
    else:
        return "HOLD", combined_prob

# Adaptive risk SL/TP based on ATR & confidence
def compute_sl_tp(last_close, atr, direction, confidence, risk_factor=1.5):
    adj_factor = risk_factor * confidence
    if direction=="BUY":
        sl = last_close - atr*adj_factor
        tp = last_close + atr*adj_factor*2
    elif direction=="SELL":
        sl = last_close + atr*adj_factor
        tp = last_close - atr*adj_factor*2
    else:
        sl,tp = None,None
    return sl,tp

# ===============================
# 5️⃣ TRAIN MODELS
# ===============================
def train_models(merged_df):
    feature_cols = [c for c in merged_df.columns if c not in ['timestamp', 'close_1h']]
    X = merged_df[feature_cols].values
    y = np.where(merged_df['close_1h'].shift(-1) > merged_df['close_1h'], 1, 0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, shuffle=False)

    # Gradient Boosting
    gb_model = GradientBoostingClassifier(n_estimators=300, max_depth=6)
    gb_model.fit(X_train, y_train)

    # Transformer
    seq_len = 10
    train_dataset = TimeSeriesDataset(X_train, y_train, seq_len)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    transformer_model = TransformerModel(X_train.shape[1])
    lstm_model = LSTMModel(X_train.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer_transformer = torch.optim.Adam(transformer_model.parameters(), lr=0.001)
    optimizer_lstm = torch.optim.Adam(lstm_model.parameters(), lr=0.001)

    for epoch in range(5):
        for xb, yb in train_loader:
            # Transformer
            optimizer_transformer.zero_grad()
            preds_t = transformer_model(xb)
            loss_t = criterion(preds_t, yb)
            loss_t.backward()
            optimizer_transformer.step()
            # LSTM
            optimizer_lstm.zero_grad()
            preds_l = lstm_model(xb)
            loss_l = criterion(preds_l, yb)
            loss_l.backward()
            optimizer_lstm.step()
        print(f"Epoch {epoch+1}: Transformer loss={loss_t.item():.4f}, LSTM loss={loss_l.item():.4f}")

    return gb_model, transformer_model, lstm_model, scaler

# ===============================
# 6️⃣ FLASK API
# ===============================
@app.route("/generate_signal", methods=["POST"])
def generate_signal():
    uploaded_csv_folder = "csv_uploads"
    dfs = load_csvs(uploaded_csv_folder)
    for tf in dfs:
        dfs[tf] = add_technical_indicators(dfs[tf])
    merged_df = merge_timeframes(dfs)
    gb_model, transformer_model, lstm_model, scaler = train_models(merged_df)

    feature_cols = [c for c in merged_df.columns if c not in ['timestamp', 'close_1h']]
    X_scaled = scaler.transform(merged_df[feature_cols].values)
    last_row = merged_df.iloc[-1]

    action, confidence = ensemble_signal(gb_model, transformer_model, lstm_model, X_scaled)
    sl,tp = compute_sl_tp(last_row['close_1h'], last_row['atr_1h'], action, confidence)

    return jsonify({
        "Action": action,
        "Confidence": round(confidence,2),
        "Entry": last_row['close_1h'],
        "Stop_Loss": sl,
        "Take_Profit": tp
    })

# ===============================
# 7️⃣ RUN APP
# ===============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
