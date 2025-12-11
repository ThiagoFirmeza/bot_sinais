# bot_ml_telegram.py
"""
Versão sem TensorFlow — usa scikit-learn (LinearRegression) para previsões leves.
Mantém sua estrutura: Binance apenas leitura, sinais via Telegram, WAIT/OPEN, pré-alerta, check_result.

Alterações para mais sinais e sensibilidade:
- Threshold adaptativo (volatilidade)
- Cooldown reduzido (60s)
- Pesos ajustados para diff_rel / momentum / volume
- Regra fallback por razão buy/sell
- Mantém inversão BUY/SELL conforme solicitado
"""

import os
import asyncio
import time
from datetime import datetime, timedelta
import json
import numpy as np
import pandas as pd

# Binance (usado apenas para dados)
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceRequestException

# ML leve
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import joblib

# Telegram async
import aiohttp
import ssl   # para bypass SSL quando necessário

# ---------------- CONFIGURAÇÕES ----------------
BINANCE_API_KEY = ""
BINANCE_API_SECRET = ""

# preencha com seu token e chat id
TELEGRAM_TOKEN = "7974148194:AAFHnTPX847dnD76ch8JKJjeQy8Q6coCzz4"
TELEGRAM_CHAT_ID = "1289891780"

SYMBOL = "BTCUSDT"
TIMEFRAME = "5m"
WINDOW = 20
MODEL_PATH = "linreg_model.joblib"
SCALER_PATH = "scaler.save"

# Sensibilidade / frequência (ajuste esses se quiser ainda mais sinais)
PRED_THRESHOLD_BASE = 0.0005   # limiar base (menor -> mais sinais)
PRED_THRESHOLD_MIN = 0.0002
COOLDOWN_SECONDS = 60          # tempo mínimo entre sinais (segundos)
TRAIN_IF_NOT_EXIST = True
MAX_KLINES = 500
VOLUME_WEIGHT = 0.5            # quanto o volume aumenta os scores
MOMENTUM_WEIGHT = 0.8          # peso do momentum (mantido)
RATIO_FALLBACK = 1.4           # se buy_score/sell_score > ratio e buy_score > tiny, aceita sinal
MIN_SCORE_FOR_RATIO = 0.0002
ANTECIPACAO_SEGUNDOS = 15

# ---------------- ESTADO GLOBAL ----------------
operacao_aberta = {'status': 'WAIT', 'signal': None, 'entry_time': None,
                   'entry_price': None, 'candle_end_time': None, 'open_time': None}
last_signal_time = None
daily_stats = {'date': datetime.now().date(), 'wins': 0, 'losses': 0}

# ---------------- INICIALIZAÇÃO ----------------
client = Client(BINANCE_API_KEY, BINANCE_API_SECRET)
model = None
scaler = None

# ---------------- TELEGRAM (com bypass SSL) ----------------
async def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("⚠️ Telegram não configurado. Mensagem:", text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}

    try:
        ssl_context = ssl._create_unverified_context()
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=10, ssl=ssl_context) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    print("Erro ao enviar Telegram:", resp.status, body)
    except Exception as e:
        print("Erro Telegram:", e)

# ---------------- UTIL: grava CSV de sinais (opcional) ----------------
CSV_LOG = "signals_log.csv"

def ensure_csv():
    if not os.path.exists(CSV_LOG):
        import csv
        with open(CSV_LOG, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp","stage","signal","entry_price","pred_price","diff_pct","momentum","vol_ratio","buy_score","sell_score","result","result_price"])

def log_signal_row(stage, signal, entry_price="", pred_price="", diff_pct="", mom="", vol_ratio="", buy_score="", sell_score="", result="", result_price=""):
    ensure_csv()
    import csv
    with open(CSV_LOG, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(), stage, signal, entry_price, pred_price, diff_pct, mom, vol_ratio, buy_score, sell_score, result, result_price])

# ---------------- DADOS BINANCE (SOMENTE LEITURA) ----------------
def get_candles(symbol=SYMBOL, interval=TIMEFRAME, limit=MAX_KLINES):
    try:
        klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)
    except (BinanceAPIException, BinanceRequestException) as e:
        print("Erro Binance API:", e)
        return None
    except Exception as e:
        print("Erro geral ao buscar candles:", e)
        return None

    df = pd.DataFrame(klines, columns=[
        'open_time','open','high','low','close','volume','close_time',
        'quote_asset_volume','trades','taker_buy_volume','taker_buy_quote','ignore'
    ])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
    df[['open','high','low','close','volume']] = df[['open','high','low','close','volume']].astype(float)
    return df

# ---------------- PREPROCESSAMENTO ----------------
def prepare_data_for_model(df, window=WINDOW):
    prices = df['close'].values.reshape(-1,1)
    global scaler
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0,1))
        scaled = scaler.fit_transform(prices)
    else:
        try:
            scaled = scaler.transform(prices)
        except Exception:
            # fallback: refit scaler
            scaler = MinMaxScaler(feature_range=(0,1))
            scaled = scaler.fit_transform(prices)

    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i-window:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, window)
    y = np.array(y)
    return X, y, scaler

# ---------------- MODELO ----------------
def train_or_load_model(force_retrain=False):
    global model, scaler
    if os.path.exists(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            print("Scaler carregado.")
        except Exception:
            scaler = None

    if os.path.exists(MODEL_PATH) and not force_retrain:
        try:
            model = joblib.load(MODEL_PATH)
            print("Modelo carregado de", MODEL_PATH)
            return
        except Exception as e:
            print("Falha ao carregar modelo salvo:", e)
            model = None

    print("Treinando modelo LinearRegression...")
    df = get_candles()
    if df is None or len(df) < WINDOW + 50:
        raise RuntimeError("Dados insuficientes")

    X, y, _ = prepare_data_for_model(df, window=WINDOW)
    lr = LinearRegression()
    lr.fit(X, y)

    joblib.dump(lr, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    model = lr
    print("Treino finalizado.")

# ---------------- INDICADORES ----------------
def compute_momentum(df, lookback=3):
    if len(df) < lookback + 1:
        return 0.0
    return (df['close'].iloc[-1] - df['close'].iloc[-1-lookback]) / df['close'].iloc[-1-lookback]

def compute_volume_signal(df):
    if len(df) < 21:
        return 1.0
    recent = df['volume'].iloc[-1]
    avg = df['volume'].iloc[-21:-1].mean()
    if avg == 0:
        return 1.0
    return recent / avg

def compute_volatility(df, lookback=30):
    # volatilidade log-returns dos últimos lookback closes
    if len(df) < lookback + 2:
        return 0.0
    closes = df['close'].astype(float).values[-lookback:]
    logrets = np.diff(np.log(closes + 1e-12))
    return float(np.nanstd(logrets))

def safe_inverse_transform(scaler_obj, scaled_value):
    try:
        arr = np.array(scaled_value).reshape(-1,1)
        inv = scaler_obj.inverse_transform(arr)
        return float(inv[0][0])
    except Exception as e:
        print("Erro no inverse_transform:", e, "scaled_value:", scaled_value)
        return float("nan")

# ---------------- PREVISÃO + DECISÃO (AJUSTADA) ----------------
def predict_price_and_signal():
    """
    Retorna: (signal_or_None, info_dict)
    info_dict contém: pred_price, last_price, diff_rel, mom, vol_ratio, buy_score, sell_score
    """
    global model, scaler, last_signal_time

    df = get_candles()
    if df is None:
        return None, {"reason":"no_data"}

    if len(df) < WINDOW + 5:
        return None, {"reason":"not_enough_data"}

    X_all, y_all, _ = prepare_data_for_model(df, window=WINDOW)

    if model is None:
        try:
            train_or_load_model()
        except Exception as e:
            return None, {"reason": f"model_error:{e}"}

    try:
        xlast = X_all[-1].reshape(1, -1)
    except Exception as e:
        return None, {"reason": f"prep_error:{e}"}

    try:
        pred_scaled = model.predict(xlast)[0]
    except Exception as e:
        return None, {"reason": f"predict_error:{e}"}

    pred_price = safe_inverse_transform(scaler, pred_scaled)
    last_price = float(df['close'].iloc[-1])

    if pd.isna(pred_price) or last_price == 0:
        return None, {"reason":"invalid_pred_or_price", "pred_price":pred_price, "last_price": last_price}

    diff_rel = (pred_price - last_price) / last_price
    mom = compute_momentum(df, lookback=3)
    vol_ratio = compute_volume_signal(df)
    volat = compute_volatility(df, lookback=30)

    # dynamic threshold: lower when market is calm, higher when volatile
    dynamic_threshold = max(PRED_THRESHOLD_MIN, PRED_THRESHOLD_BASE * (1.0 + volat * 2.0))
    # ensure not below min
    dynamic_threshold = max(dynamic_threshold, PRED_THRESHOLD_MIN)

    # build scores (float)
    # heavier weight to diff_rel and momentum; volume amplifies
    buy_score = 0.0
    sell_score = 0.0

    # diff contributes directly
    if diff_rel > 0:
        buy_score += float(diff_rel) * 1.0
    elif diff_rel < 0:
        sell_score += float(-diff_rel) * 1.0

    # momentum contributes
    if mom > 0:
        buy_score += float(abs(mom)) * MOMENTUM_WEIGHT
    else:
        sell_score += float(abs(mom)) * MOMENTUM_WEIGHT

    # amplify by volume ratio (soft)
    buy_score *= (1 + max(0, vol_ratio - 1) * VOLUME_WEIGHT)
    sell_score *= (1 + max(0, vol_ratio - 1) * VOLUME_WEIGHT)

    # convert to floats (defensive)
    buy_score = float(buy_score)
    sell_score = float(sell_score)

    now_ts = time.time()
    if last_signal_time and now_ts - last_signal_time < COOLDOWN_SECONDS:
        time_left = float(COOLDOWN_SECONDS - (now_ts - last_signal_time))
        return None, {"reason":"cooldown", "time_left": time_left, "buy_score": buy_score, "sell_score": sell_score}

    chosen = None

    # primary rule: exceed dynamic threshold
    
    if sell_score > buy_score and sell_score > dynamic_threshold:
        chosen = "SELL"   # NOTE: will invert before returning
    elif buy_score > sell_score and buy_score > dynamic_threshold:
        chosen = "BUY"
    else:
        # fallback rule: ratio-based (if one side clearly stronger)
        if sell_score == 0:
            ratio = float('inf') if buy_score > 0 else 1.0
        else:
            ratio = buy_score / sell_score

        if ratio >= RATIO_FALLBACK and buy_score > MIN_SCORE_FOR_RATIO:
            chosen = "SELL"
        else:
            # inverse ratio for sell
            if buy_score == 0:
                ratio2 = float('inf') if sell_score > 0 else 1.0
            else:
                ratio2 = sell_score / buy_score
            if ratio2 >= RATIO_FALLBACK and sell_score > MIN_SCORE_FOR_RATIO:
                chosen = "BUY"

    # no strong signal
    if chosen is None:
        return None, {"reason":"no_strong_signal", "buy_score": float(buy_score), "sell_score": float(sell_score), "dynamic_threshold": float(dynamic_threshold), "volatility": float(volat)}

    # update cooldown
    last_signal_time = now_ts

    # inversion requested: swap BUY <-> SELL on output
    if chosen == "BUY":
        out_signal = "SELL"
    else:
        out_signal = "BUY"

    info = {
        "pred_price": float(pred_price),
        "last_price": float(last_price),
        "diff_rel": float(diff_rel),
        "mom": float(mom),
        "vol_ratio": float(vol_ratio),
        "buy_score": float(buy_score),
        "sell_score": float(sell_score),
        "dynamic_threshold": float(dynamic_threshold),
        "volatility": float(volat),
        "raw_pred_scaled": float(pred_scaled)
    }

    # debug print
    print(f"[PRED] chosen={chosen} -> out={out_signal} pred={pred_price:.2f} last={last_price:.2f} diff_rel={diff_rel:+.6f} buy_score={buy_score:.6f} sell_score={sell_score:.6f} thresh={dynamic_threshold:.6f} vol={volat:.6f}")

    return out_signal, info

# ---------------- PRÉ-ALERTA ----------------
async def send_pre_alert_ml(target_candle_close):
    signal, info = predict_price_and_signal()
    if signal is None:
        # apenas log (info já em floats)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Sem sinal ML: {info}")
        return False

    last_price = float(info.get('last_price'))
    pred_price = float(info.get('pred_price'))
    diff = float((pred_price - last_price) / last_price * 100)

    msg = f"""🔔 <b>PRÉ-ALERTA ML</b>
Sinal: <b>{signal}</b>
Preço atual: {last_price:.2f}
Preço previsto: {pred_price:.2f} ({diff:.2f}%)
Momentum: {info.get('mom'):.4f} | VolumeRatio: {info.get('vol_ratio'):.2f}
Scores: buy={info.get('buy_score'):.6f} sell={info.get('sell_score'):.6f} | Thresh: {info.get('dynamic_threshold'):.6f}
Timeframe: {TIMEFRAME}
Fechamento do candle alvo: {target_candle_close.strftime('%Y-%m-%d %H:%M:%S')}
"""
    await send_telegram(msg)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Pré-alerta ML {signal} enviado. ✅")

    try:
        log_signal_row("pre_alert", signal, f"{last_price:.8f}", f"{pred_price:.8f}", f"{diff:.6f}", f"{info.get('mom'):.6f}", f"{info.get('vol_ratio'):.3f}", f"{info.get('buy_score'):.8f}", f"{info.get('sell_score'):.8f}")
    except Exception:
        pass

    global operacao_aberta
    operacao_aberta = {
        'status': 'OPEN',
        'signal': signal,
        'entry_time': target_candle_close,
        'entry_price': last_price,
        'candle_end_time': target_candle_close,
        'open_time': datetime.now()
    }
    return True

# ---------------- CHECK RESULT ----------------
async def check_result():
    global operacao_aberta, daily_stats
    if operacao_aberta['status'] != 'OPEN':
        return

    df = get_candles()
    if df is None or len(df) < 3:
        print("Dados insuficientes para check_result.")
        return

    candle_end = operacao_aberta['candle_end_time']
    mask = df['close_time'] == pd.to_datetime(candle_end)
    if mask.any():
        idx = df[mask].index[0]
    else:
        idx = len(df) - 2

    result_idx = idx + 1 if idx + 1 < len(df) else len(df)-1

    result_close = float(df.iloc[result_idx]['close'])
    entry_price = float(operacao_aberta['entry_price'])
    signal = operacao_aberta['signal']

    win = False
    if signal == "BUY" and result_close > entry_price:
        win = True
    if signal == "SELL" and result_close < entry_price:
        win = True

    if win:
        daily_stats['wins'] += 1
        text = f"✅ WIN detected for {signal}. Entry {entry_price:.2f} -> Close {result_close:.2f}"
        result_flag = "WIN"
    else:
        daily_stats['losses'] += 1
        text = f"❌ LOSS detected for {signal}. Entry {entry_price:.2f} -> Close {result_close:.2f}"
        result_flag = "LOSS"

    await send_telegram(text)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")

    try:
        log_signal_row("result", f"RESULT_{signal}", f"{entry_price:.8f}", "", "", "", "", result_flag, f"{result_close:.8f}")
    except:
        pass

    operacao_aberta = {'status': 'WAIT', 'signal': None, 'entry_time': None,
                       'entry_price': None, 'candle_end_time': None, 'open_time': None}

# ---------------- AUX ----------------
def proximo_fechamento_candle(now, interval_minutes):
    minute = (now.minute // interval_minutes) * interval_minutes
    base = now.replace(minute=minute, second=0, microsecond=0)
    if base <= now:
        base = base + timedelta(minutes=interval_minutes)
    return base

# ---------------- LOOP PRINCIPAL ----------------
async def run_bot():
    global daily_stats, operacao_aberta

    try:
        await send_telegram("🤖 Bot de Sinais ML (apenas Telegram) Conectado! ✅")
        print("Telegram OK")
    except Exception:
        print("Erro ao iniciar Telegram")

    try:
        if TRAIN_IF_NOT_EXIST:
            train_or_load_model(force_retrain=False)
    except Exception as e:
        print("Erro ao carregar/treinar modelo:", e)

    print("------------------------------------------")
    print("🤖 Bot de Sinais ML Iniciado")
    print("------------------------------------------")

    if TIMEFRAME.endswith('m'):
        interval_minutes = int(TIMEFRAME[:-1])
    else:
        print("Erro TIMEFRAME")
        return

    ensure_csv()

    while True:
        now = datetime.now()
        current_time = now.strftime('%H:%M:%S')

        if now.date() != daily_stats['date']:
            daily_stats['date'] = now.date()
            daily_stats['wins'] = 0
            daily_stats['losses'] = 0

        if operacao_aberta['status'] == 'WAIT':
            target_candle_close = proximo_fechamento_candle(now, interval_minutes)
            target_alert_time = target_candle_close - timedelta(seconds=ANTECIPACAO_SEGUNDOS)

            if now > target_alert_time:
                target_candle_close = proximo_fechamento_candle(target_candle_close + timedelta(seconds=1), interval_minutes)
                target_alert_time = target_candle_close - timedelta(seconds=ANTECIPACAO_SEGUNDOS)

            sleep_duration = (target_alert_time - now).total_seconds()

            print(f"[{current_time}] WAIT. Pré-Alerta em {sleep_duration:.2f}s...")
            await asyncio.sleep(max(1, sleep_duration))

            await send_pre_alert_ml(target_candle_close)

        elif operacao_aberta['status'] == 'OPEN':
            target_time = operacao_aberta['candle_end_time'] + timedelta(minutes=interval_minutes) + timedelta(seconds=5)

            if operacao_aberta['open_time'] and now > operacao_aberta['open_time'] + timedelta(minutes=interval_minutes, seconds=15):
                print(f"[{current_time}] Operação presa. Reset.")
                operacao_aberta = {'status':'WAIT','signal':None,'entry_time':None,
                                   'entry_price':None,'candle_end_time':None,'open_time':None}
                continue

            if now < target_time:
                sleep_duration = (target_time - now).total_seconds()
                print(f"[{current_time}] OPEN. Resultado em {sleep_duration:.2f}s...")
                await asyncio.sleep(max(1, sleep_duration))

            await check_result()

# ---------------- EXECUÇÃO ----------------
if __name__ == "__main__":
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        print("Bot encerrado pelo usuário.")
    except Exception as e:
        print("Erro fatal:", e)