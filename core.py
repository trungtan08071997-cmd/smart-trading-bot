# -*- coding: utf-8 -*-
"""
core.py — khối logic thuần của AI CRYPTO SCANNER v3.3
Không phụ thuộc Streamlit. Dùng chung cho: app Streamlit, runner headless (GitHub Actions).
Đặt cùng thư mục với runner.py.
"""
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

FEATURES = [
    'rsi', 'macd_n', 'macd_hist_n', 'bb_pct', 'bb_width', 'atr_pct',
    'ema12_d', 'ema20_d', 'ema50_d', 'ema_spread',
    'ret_1', 'ret_5', 'ret_10', 'ret_20', 'vol_20',
    'dist_high_20', 'dist_low_20',
    'body_size', 'upper_shadow', 'lower_shadow', 'volume_ratio',
    'btc_ret5', 'btc_trend', 'btc_vol',
    'btc_corr_30', 'btc_corr_90', 'btc_regime',
]
WARMUP = 60
FEE = 0.001
SLIP = 0.0005
ROUND_TRIP_COST = 2 * (FEE + SLIP)

STABLE_BASES = {
    'USDC', 'USDT', 'FDUSD', 'TUSD', 'USDP', 'DAI', 'BUSD', 'USDD', 'USDE', 'USD1',
    'PYUSD', 'EUR', 'EURI', 'AEUR', 'GBP', 'BRL', 'TRY', 'RLUSD', 'XUSD', 'BFUSD', 'USDS',
}


def breakeven_prob(tp, sl):
    return (sl + ROUND_TRIP_COST) / (tp + sl)


def btc_filter_ok(mode, side, btc_trend, btc_corr, corr_thr):
    if mode == 'off':
        return True
    if np.isnan(btc_trend):
        return False
    if mode == 'smart':
        if btc_corr <= -corr_thr:
            return btc_trend <= 0 if side == 'long' else btc_trend >= 0
        if abs(btc_corr) < corr_thr:
            return True
    return btc_trend >= 0 if side == 'long' else btc_trend <= 0


def barrier_pair(atr_pct, mode, tp_v, sl_v):
    if mode == 'ATR':
        return float(np.clip(tp_v * atr_pct, 0.005, 0.30)), float(np.clip(sl_v * atr_pct, 0.005, 0.20))
    return tp_v / 100.0, sl_v / 100.0


def pre_gate(flow, btc_trend, btc_corr, tp, sl, cfg):
    alive, reasons = [], {}
    for side in ('long', 'short'):
        if side == 'short' and not cfg['allow_short']:
            reasons[side] = 'x'
            continue
        if np.isnan(tp) or np.isnan(sl) or tp / sl < cfg['rr_min']:
            reasons[side] = 'rr_low'
            continue
        if not btc_filter_ok(cfg['btc_filter'], side, btc_trend, btc_corr, cfg['corr_thr']):
            reasons[side] = 'btc'
            continue
        if (side == 'long' and flow < cfg['flow_min']) or (side == 'short' and flow > 100 - cfg['flow_min']):
            reasons[side] = 'flow'
            continue
        alive.append(side)
        reasons[side] = 'ok'
    return alive, reasons


def add_indicators(df, btc_ctx=None):
    df = df.copy().reset_index(drop=True)
    c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['volume']

    df['returns'] = c.pct_change()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    df['rsi'] = np.where(loss == 0, np.where(gain == 0, 50.0, 100.0), rsi)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df['ema12'], df['ema26'] = ema12, ema26
    df['ema20'] = c.ewm(span=20, adjust=False).mean()
    df['ema50'] = c.ewm(span=50, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df['macd'] = macd
    df['macd_hist'] = macd - macd_sig
    df['macd_n'] = macd / c
    df['macd_hist_n'] = df['macd_hist'] / c

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    upper, lower = sma20 + 2 * std20, sma20 - 2 * std20
    df['bb_pct'] = (c - lower) / (upper - lower)
    df['bb_width'] = (upper - lower) / sma20

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df['atr_pct'] = df['atr'] / c

    df['ema12_d'] = ema12 / c - 1
    df['ema20_d'] = df['ema20'] / c - 1
    df['ema50_d'] = df['ema50'] / c - 1
    df['ema_spread'] = ema12 / ema26 - 1

    df['ret_1'] = df['returns']
    df['ret_5'] = c.pct_change(5)
    df['ret_10'] = c.pct_change(10)
    df['ret_20'] = c.pct_change(20)
    df['vol_20'] = df['returns'].rolling(20).std()
    df['dist_high_20'] = c / h.rolling(20).max() - 1
    df['dist_low_20'] = c / l.rolling(20).min() - 1

    df['body_size'] = (c - o).abs() / o
    df['upper_shadow'] = (h - np.maximum(o, c)) / o
    df['lower_shadow'] = (np.minimum(o, c) - l) / o
    df['volume_ma'] = v.rolling(20).mean()
    df['volume_ratio'] = (v / df['volume_ma']).clip(upper=10)

    if btc_ctx is not None:
        df = df.merge(btc_ctx, on='timestamp', how='left')
        for col in ['btc_ret5', 'btc_trend', 'btc_vol', 'btc_ret1']:
            df[col] = df[col].ffill().fillna(0.0)
    else:
        for col in ['btc_ret5', 'btc_trend', 'btc_vol', 'btc_ret1']:
            df[col] = 0.0

    df['btc_corr_30'] = df['returns'].rolling(30).corr(df['btc_ret1']).clip(-1, 1).fillna(0.0)
    df['btc_corr_90'] = df['returns'].rolling(90).corr(df['btc_ret1']).clip(-1, 1).fillna(0.0)
    df['btc_regime'] = np.where(df['btc_trend'] > 0.02, 1.0, np.where(df['btc_trend'] < -0.02, -1.0, 0.0))

    ema_s = 0.5 * np.sign(ema12 - ema26) + 0.5 * np.sign(c - df['ema50'])
    macd_s = np.sign(df['macd_hist'])
    rsi_s = np.clip((df['rsi'] - 50) / 20, -1, 1)
    rsi_s = np.where(df['rsi'] > 75, -0.5, np.where(df['rsi'] < 25, 0.5, rsi_s))
    bb_s = np.clip((df['bb_pct'] - 0.5) * 2, -1, 1)
    vol_s = np.sign(c - o) * np.clip(df['volume_ratio'] - 1, 0, 1)
    raw = (0.30 * ema_s.to_numpy() + 0.25 * macd_s.to_numpy() + 0.20 * np.asarray(rsi_s)
           + 0.10 * bb_s.to_numpy() + 0.15 * vol_s.to_numpy())
    df['flow'] = 50 + 50 * raw

    df = df.replace([np.inf, -np.inf], np.nan)
    cols = [df.columns.get_loc(x) for x in FEATURES + ['flow']]
    df.iloc[:WARMUP, cols] = np.nan
    return df


def make_barriers(df, mode, tp_v, sl_v):
    if mode == 'ATR':
        tp = np.clip(tp_v * df['atr_pct'].to_numpy(), 0.005, 0.30)
        sl = np.clip(sl_v * df['atr_pct'].to_numpy(), 0.005, 0.20)
    else:
        tp = np.full(len(df), tp_v / 100.0)
        sl = np.full(len(df), sl_v / 100.0)
    return tp, sl


def _first_idx(mask):
    return float(np.argmax(mask)) if mask.any() else np.inf


def make_labels(df, tp_arr, sl_arr, horizon):
    o, h, l = df['open'].to_numpy(), df['high'].to_numpy(), df['low'].to_numpy()
    n = len(df)
    yb = np.full(n, np.nan)
    ys = np.full(n, np.nan)
    for i in range(max(n - horizon, 0)):
        tp, sl = tp_arr[i], sl_arr[i]
        if np.isnan(tp) or np.isnan(sl):
            continue
        entry = o[i + 1]
        hi = h[i + 1:i + 1 + horizon]
        lo = l[i + 1:i + 1 + horizon]
        t_idx = _first_idx(hi >= entry * (1 + tp))
        s_idx = _first_idx(lo <= entry * (1 - sl))
        yb[i] = 1.0 if t_idx < s_idx else 0.0
        t_idx = _first_idx(lo <= entry * (1 - tp))
        s_idx = _first_idx(hi >= entry * (1 + sl))
        ys[i] = 1.0 if t_idx < s_idx else 0.0
    return yb, ys


def _safe_auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return 0.5


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_models(fast):
    n = 80 if fast else 150
    return {
        'Random Forest': RandomForestClassifier(
            n_estimators=n, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=n, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            eval_metric='logloss', random_state=42, n_jobs=-1, verbosity=0),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=n, max_depth=3, num_leaves=7, learning_rate=0.05, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, min_child_samples=15, random_state=42, verbose=-1, n_jobs=-1),
    }


def _ens_raw(models, weights, X):
    tot = sum(weights[n] for n in models)
    if tot <= 0:
        weights = {n: 1.0 for n in models}
        tot = float(len(models))
    p = np.zeros(len(X))
    for n, m in models.items():
        p += weights[n] * m.predict_proba(X)[:, 1]
    return p / tot


def side_predict(side, X):
    raw = _ens_raw(side['models'], side['weights'], X)
    if side.get('calib') is not None:
        return side['calib'].predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
    return raw


def train_side(X_tr, y_tr, X_va, y_va, X_te=None, y_te=None, fast=True):
    if len(np.unique(y_tr)) < 2 or y_tr.sum() < 8:
        return None
    models, auc_val = {}, {}
    for name, m in _make_models(fast).items():
        try:
            m.fit(X_tr, y_tr)
            models[name] = m
            auc_val[name] = _safe_auc(y_va, m.predict_proba(X_va)[:, 1])
        except Exception:
            continue
    if not models:
        return None
    weights = {n: max(a - 0.5, 0.0) for n, a in auc_val.items()}
    if sum(weights.values()) <= 0:
        weights = {n: 1.0 for n in models}
    side = {'models': models, 'weights': weights, 'calib': None,
            'model_auc_val': auc_val, 'n_pos_train': int(y_tr.sum()), 'n_train': int(len(y_tr))}
    pv_raw = _ens_raw(models, weights, X_va)
    if len(np.unique(y_va)) == 2:
        side['calib'] = LogisticRegression(C=1.0).fit(_logit(pv_raw).reshape(-1, 1), y_va)
    pv = side_predict(side, X_va)
    side['auc_val'] = _safe_auc(y_va, pv)
    side['auc'] = side['auc_val']
    side['base_rate_val'] = float(np.mean(y_va))
    if X_te is not None and y_te is not None and len(y_te) > 0:
        pt = side_predict(side, X_te)
        side['auc_test'] = _safe_auc(y_te, pt)
        side['auc'] = side['auc_test']
        side['base_rate'] = float(np.mean(y_te))
        k = max(5, int(len(pt) * 0.2))
        side['top_prec'] = float(np.mean(np.asarray(y_te)[np.argsort(-pt)[:k]]))
        side['model_auc_test'] = {n: _safe_auc(y_te, m.predict_proba(X_te)[:, 1]) for n, m in models.items()}
        side['n_test'] = int(len(y_te))
    return side


def fit_models(df, tp_arr, sl_arr, horizon, fast=True, with_test=True):
    yb, ys = make_labels(df, tp_arr, sl_arr, horizon)
    d = df[FEATURES].copy()
    d['y_buy'], d['y_sell'] = yb, ys
    d = d.dropna()
    n = len(d)
    if n < 200:
        return None
    if with_test:
        i1, i2 = int(n * 0.6), int(n * 0.8)
        tr, va, te = d.iloc[:max(i1 - horizon, 0)], d.iloc[i1:max(i2 - horizon, i1)], d.iloc[i2:]
    else:
        i1 = int(n * 0.75)
        tr, va, te = d.iloc[:max(i1 - horizon, 0)], d.iloc[i1:], None
    if len(tr) < 120 or len(va) < 30:
        return None
    scaler = StandardScaler().fit(tr[FEATURES].to_numpy())
    f = lambda part: scaler.transform(part[FEATURES].to_numpy())
    Xtr, Xva = f(tr), f(va)
    Xte = f(te) if te is not None and len(te) > 0 else None
    out = {'scaler': scaler, 'n_train': len(tr),
           'te_index': te.index.to_numpy() if te is not None and len(te) > 0 else None,
           'va_index': va.index.to_numpy()}
    for key, col in (('buy', 'y_buy'), ('sell', 'y_sell')):
        out[key] = train_side(
            Xtr, tr[col].to_numpy().astype(int), Xva, va[col].to_numpy().astype(int),
            Xte, te[col].to_numpy().astype(int) if Xte is not None else None, fast)
    return out


def arima_signal(close, steps, order, z_thr, lookback):
    s = np.asarray(close, dtype=float)[-lookback:]
    if len(s) < 60 or np.any(s <= 0):
        return None
    s = np.log(s)
    p, d, q = order
    trend = 'c' if d == 0 else ('t' if d == 1 else 'n')
    for tr in (trend, 'n'):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = ARIMA(s, order=order, trend=tr).fit()
                pred = np.asarray(res.get_forecast(steps=steps).predicted_mean)
            chg = float(pred[-1] - s[-1])
            sigma = float(np.std(np.diff(s)) * np.sqrt(steps))
            z = chg / sigma if sigma > 0 else 0.0
            trend_txt = 'UP' if z > z_thr else ('DOWN' if z < -z_thr else 'FLAT')
            return {'trend': trend_txt, 'pct': (np.exp(chg) - 1) * 100, 'z': z,
                    'aic': float(res.aic), 'pred': [float(x) for x in np.exp(pred)]}
        except Exception:
            continue
    return None


def arima_ok(side, trend, mode):
    if mode == 'off':
        return True
    want = 'UP' if side == 'long' else 'DOWN'
    if trend == want:
        return True
    return mode == 'loose' and trend == 'FLAT'


def simulate_trade(o, h, l, c, ts, i, side, tp, sl, horizon):
    n = len(c)
    j0 = i + 1
    entry = o[j0]
    last = min(i + horizon, n - 1)
    if side == 'long':
        tp_lvl, sl_lvl = entry * (1 + tp), entry * (1 - sl)
    else:
        tp_lvl, sl_lvl = entry * (1 - tp), entry * (1 + sl)
    exit_price, reason, exit_idx = None, None, last
    for j in range(j0, last + 1):
        if side == 'long':
            if l[j] <= sl_lvl:
                exit_price, reason = min(sl_lvl, o[j]), 'SL'
            elif h[j] >= tp_lvl:
                exit_price, reason = tp_lvl, 'TP'
        else:
            if h[j] >= sl_lvl:
                exit_price, reason = max(sl_lvl, o[j]), 'SL'
            elif l[j] <= tp_lvl:
                exit_price, reason = tp_lvl, 'TP'
        if reason:
            exit_idx = j
            break
    if reason is None:
        exit_price, reason = c[last], 'Hết kỳ'
    direction = 1 if side == 'long' else -1
    pnl = (direction * (exit_price - entry) / entry - ROUND_TRIP_COST) * 100
    trade = {
        'Ngày vào': ts[j0], 'Ngày ra': ts[exit_idx], 'Loại': 'MUA' if side == 'long' else 'BÁN',
        'Giá vào': float(f"{entry:.6g}"), 'Giá ra': float(f"{exit_price:.6g}"),
        'TP': float(f"{tp_lvl:.6g}"), 'SL': float(f"{sl_lvl:.6g}"),
        'Lợi nhuận %': round(pnl, 2), 'Kết quả': reason, 'Thắng': pnl > 0, 'Số nến': exit_idx - j0 + 1,
    }
    return trade, exit_idx


def simulate_exit_stats(df, tp_arr, sl_arr, horizon, idxs, side):
    o, h, l, c = (df[k].to_numpy() for k in ('open', 'high', 'low', 'close'))
    ts = df['timestamp'].to_numpy()
    holds, reasons, pnls = [], [], []
    for i in idxs:
        i = int(i)
        if i + 1 >= len(df) or np.isnan(tp_arr[i]) or np.isnan(sl_arr[i]):
            continue
        tr, _ = simulate_trade(o, h, l, c, ts, i, side, tp_arr[i], sl_arr[i], horizon)
        holds.append(tr['Số nến'])
        reasons.append(tr['Kết quả'])
        pnls.append(tr['Lợi nhuận %'])
    if not holds:
        return None
    holds = np.asarray(holds, float)
    pnls = np.asarray(pnls, float)
    return {'n': len(holds),
            'hold_med': float(np.median(holds)), 'hold_mean': float(holds.mean()),
            'hold_p25': float(np.percentile(holds, 25)), 'hold_p75': float(np.percentile(holds, 75)),
            'tp_share': float(np.mean([r == 'TP' for r in reasons]) * 100),
            'sl_share': float(np.mean([r == 'SL' for r in reasons]) * 100),
            'exp_share': float(np.mean([r == 'Hết kỳ' for r in reasons]) * 100),
            'win': float(np.mean(pnls > 0) * 100), 'avg_pnl': float(pnls.mean())}


def drift_wait(values, target, look=30, cap=60):
    s = np.asarray(values, dtype=float)[-look:]
    s = s[~np.isnan(s)]
    if len(s) < 6:
        return None
    need = target - s[-1]
    if abs(need) < 1e-9:
        return 0
    sign = 1.0 if need > 0 else -1.0
    drift = float(np.mean(np.diff(s) * sign))
    if drift <= 1e-9:
        return None
    return min(int(np.ceil(abs(need) / drift)), cap)


def walk_forward_backtest(df, horizon, tpsl_mode, tp_v, sl_v, margin, rr_min, flow_min, min_auc,
                          use_auc_gate, train_window, step, allow_short, btc_filter, corr_thr,
                          arima_mode, arima_order, arima_z, arima_lookback, progress_cb=None):
    n = len(df)
    tp_arr, sl_arr = make_barriers(df, tpsl_mode, tp_v, sl_v)
    o, h, l, c = (df[k].to_numpy() for k in ('open', 'high', 'low', 'close'))
    ts = df['timestamp'].to_numpy()
    flow = df['flow'].to_numpy()
    btc_trend = df['btc_trend'].to_numpy()
    btc_corr = df['btc_corr_30'].to_numpy()
    starts = list(range(train_window + WARMUP, n - 2, step))
    trades, busy_until, skipped_seg = [], -1, 0
    for k, seg_start in enumerate(starts):
        if progress_cb:
            progress_cb(k / max(len(starts), 1))
        a = seg_start - train_window
        fm = fit_models(df.iloc[a:seg_start], tp_arr[a:seg_start], sl_arr[a:seg_start],
                        horizon, fast=True, with_test=False)
        if fm is None:
            skipped_seg += 1
            continue
        seg_end = min(seg_start + step, n - 1)
        rows = np.arange(seg_start, seg_end)
        Xraw = df[FEATURES].iloc[seg_start:seg_end].to_numpy(dtype=float)
        ok = ~np.isnan(Xraw).any(axis=1)
        if not ok.any():
            continue
        X = np.zeros_like(Xraw)
        X[ok] = fm['scaler'].transform(Xraw[ok])
        pb = side_predict(fm['buy'], X) if fm['buy'] else np.full(len(rows), np.nan)
        ps = side_predict(fm['sell'], X) if fm['sell'] else np.full(len(rows), np.nan)
        auc_b = fm['buy']['auc'] if fm['buy'] else 0.0
        auc_s = fm['sell']['auc'] if fm['sell'] else 0.0
        for r, i in enumerate(rows):
            if not ok[r] or i < busy_until:
                continue
            tp, sl = tp_arr[i], sl_arr[i]
            if np.isnan(tp) or np.isnan(sl) or tp / sl < rr_min:
                continue
            thr = breakeven_prob(tp, sl) + margin / 100.0
            side = None
            if (pb[r] >= thr and (not use_auc_gate or auc_b >= min_auc) and flow[i] >= flow_min
                    and btc_filter_ok(btc_filter, 'long', btc_trend[i], btc_corr[i], corr_thr)):
                side = 'long'
            elif (allow_short and ps[r] >= thr and (not use_auc_gate or auc_s >= min_auc)
                  and flow[i] <= 100 - flow_min
                  and btc_filter_ok(btc_filter, 'short', btc_trend[i], btc_corr[i], corr_thr)):
                side = 'short'
            if side is None:
                continue
            if arima_mode != 'off':
                sig = arima_signal(c[:i + 1], horizon, arima_order, arima_z, arima_lookback)
                if not arima_ok(side, sig['trend'] if sig else 'FLAT', arima_mode):
                    continue
            trade, exit_idx = simulate_trade(o, h, l, c, ts, i, side, tp, sl, horizon)
            trades.append(trade)
            busy_until = exit_idx
    if progress_cb:
        progress_cb(1.0)
    first = starts[0] if starts else n - 1
    info = {'segments': len(starts), 'skipped_segments': skipped_seg,
            'buy_hold_pct': float((c[-1] / c[first] - 1) * 100) if starts else 0.0,
            'period_start': ts[first] if starts else None, 'period_end': ts[-1]}
    return trades, info


def analyze_backtest_performance(trades):
    if not trades:
        return None
    df = pd.DataFrame(trades)
    pnl = df['Lợi nhuận %'].to_numpy()
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    equity = np.concatenate([[1.0], np.cumprod(1 + pnl / 100)])
    peak = np.maximum.accumulate(equity)
    streak, max_streak = 0, 0
    for w in df['Thắng']:
        streak = 0 if w else streak + 1
        max_streak = max(max_streak, streak)
    return {
        'total_trades': len(df),
        'win_rate': round(len(wins) / len(df) * 100, 1),
        'avg_win': round(float(wins.mean()), 2) if len(wins) else 0.0,
        'avg_loss': round(float(abs(losses.mean())), 2) if len(losses) else 0.0,
        'profit_factor': round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() != 0 else float('inf'),
        'total_pnl': round(float(pnl.sum()), 2),
        'compound_pnl': round(float((equity[-1] - 1) * 100), 2),
        'max_dd': round(float((equity / peak - 1).min() * 100), 2),
        'max_loss_streak': max_streak,
        'n_long': int((df['Loại'] == 'MUA').sum()), 'n_short': int((df['Loại'] == 'BÁN').sum()),
        'expectancy': round(float(pnl.mean()), 2),
        'sharpe': round(float(pnl.mean() / pnl.std()), 2) if pnl.std() > 0 else 0.0,
        'avg_hold': round(float(df['Số nến'].mean()), 1),
    }
