import os, json, ccxt, pandas as pd, numpy as np, urllib.request, urllib.error, time as _t
from datetime import datetime, timezone
from core import (FEATURES, ROUND_TRIP_COST, add_indicators, make_barriers, barrier_pair,
                  breakeven_prob, pre_gate, arima_signal, arima_ok, fit_models,
                  side_predict, btc_filter_ok)

# ---------- CẤU HÌNH ----------
CFG = dict(margin=0.03, rr_min=1.2, flow_min=55, min_auc=0.55,
           arima_mode='strict', btc_filter='smart', corr_thr=0.30, allow_short=True)
TF, HORIZON = '4h', 12
ATR_TP, ATR_SL = 2.0, 1.5
ARIMA_ORDER, ARIMA_Z, ARIMA_LB = (1, 1, 1), 0.5, 150
MIN_VOL, MAX_COINS, MAX_SPREAD = 5_000_000, 120, 0.5
PAPER, UNIVERSE_CSV = 'paper_trades.csv', 'universe_latest.csv'

# ---------- KUCOIN (thay Binance) ----------
ex = ccxt.kucoin({
    'enableRateLimit': True,
    'timeout': 30000,
})

# ---------- DISCORD ----------
def discord(text):
    url = os.environ.get('DISCORD_WEBHOOK')
    if not url:
        print("⚠️ DISCORD_WEBHOOK chưa set — bỏ qua gửi Discord")
        return
    for chunk in [text[i:i+1900] for i in range(0, len(text), 1900)]:
        body = json.dumps({'content': chunk}).encode()
        for a in range(3):
            try:
                req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=10) as r:
                    if r.status in (200, 204):
                        print("✅ Đã gửi Discord")
                        break
            except urllib.error.HTTPError as e:
                print(f"❌ Discord HTTP {e.code}: {e.reason}")
                if e.code == 429:
                    _t.sleep(2 + a*2)
                    continue
                break  # 403/404 = webhook chết, không retry
            except Exception as e:
                print(f"⚠️ Discord lỗi: {e}")
                _t.sleep(1 + a)
# ---------- DỮ LIỆU (KuCoin) ----------
def ohlcv(sym, tf, n=1000, retries=3):
    for attempt in range(retries):
        try:
            raw = ex.fetch_ohlcv(sym, tf, limit=n)
            if raw and raw[-1][0] + ex.parse_timeframe(tf)*1000 > ex.milliseconds():
                raw = raw[:-1]
            df = pd.DataFrame(raw, columns=['timestamp','open','high','low','close','volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            if attempt == retries - 1:
                raise
            _t.sleep(2 ** attempt)
    return None

def btc_ctx(tf):
    df = ohlcv('BTC-USDT', tf, 1500); c = df['close']
    return pd.DataFrame({'timestamp': df['timestamp'], 'btc_ret1': c.pct_change(),
                         'btc_ret5': c.pct_change(5),
                         'btc_trend': c / c.ewm(span=50, adjust=False).mean() - 1,
                         'btc_vol': c.pct_change().rolling(20).std()})

# ---------- 7 CỔNG ----------
def gates(res, side):
    thr = breakeven_prob(res['tp_pct'], res['sl_pct']) + CFG['margin']
    p   = res['p_buy'] if side == 'long' else res['p_sell']
    auc = res['auc_buy'] if side == 'long' else res['auc_sell']
    g = [('Mô hình',  not np.isnan(p)),
         ('AUC',      auc >= CFG['min_auc']),
         ('R:R',      res['tp_pct']/res['sl_pct'] >= CFG['rr_min']),
         ('Xác suất', (not np.isnan(p)) and p >= thr),
         ('BTC',      btc_filter_ok(CFG['btc_filter'], side, res['btc_trend'], res['btc_corr'], CFG['corr_thr'])),
         ('Flow',     res['flow'] >= CFG['flow_min'] if side == 'long' else res['flow'] <= 100-CFG['flow_min']),
         ('ARIMA',    arima_ok(side, res['arima']['trend'] if res.get('arima') else 'FLAT', CFG['arima_mode']))]
    return g, thr

WHY = {'rr_low':'R:R', 'btc':'BTC', 'flow':'Flow', 'x':'SHORT tắt',
       'arima_flat':'ARIMA', 'arima_conflict':'ARIMA', 'arima':'ARIMA'}

def eval_coin(sym, qv, spread, bctx):
    coin = sym.replace('-USDT','')
    row = dict(coin=coin, sym=sym, vol_m=round(qv/1e6,1),
               spread=round(spread,3) if spread is not None else None,
               status='🚫', side='—', gate='—', p=None, auc=None, flow=None, corr=None,
               arima='—', entry=None, tp=None, sl=None, n_ok=0, ts=None)
    df = ohlcv(sym, TF)
    if df is None or len(df) < 300: return row
    df = add_indicators(df, bctx)
    last = df.iloc[-1]
    if np.isnan(last[FEATURES]).any() or np.isnan(last['flow']): return row
    row['ts'] = str(last['timestamp'])
    fl, bt, cc = float(last['flow']), float(last['btc_trend']), float(last['btc_corr_30'])
    row.update(flow=round(fl,1), corr=round(cc,2))
    tp, sl = barrier_pair(float(last['atr_pct']), 'ATR', ATR_TP, ATR_SL)
    alive, reasons = pre_gate(fl, bt, cc, tp, sl, CFG)
    ar = None
    if alive and CFG['arima_mode'] != 'off':
        ar = arima_signal(df['close'].to_numpy(), HORIZON, ARIMA_ORDER, ARIMA_Z, ARIMA_LB)
        tr = ar['trend'] if ar else 'FLAT'
        for s in list(alive):
            if not arima_ok(s, tr, CFG['arima_mode']):
                reasons[s] = 'arima_flat' if tr == 'FLAT' else 'arima_conflict'
        alive = [s for s in alive if arima_ok(s, tr, CFG['arima_mode'])]
    row['arima'] = ar['trend'] if ar else '—'
    side = (alive[0] if len(alive) == 1 else ('long' if fl >= 50 else 'short')) if alive \
           else ('long' if fl >= 50 else 'short')
    row['side'] = 'LONG' if side == 'long' else 'SHORT'

    if alive:
        tp_arr, sl_arr = make_barriers(df, 'ATR', ATR_TP, ATR_SL)
        fm = fit_models(df, tp_arr, sl_arr, HORIZON, fast=True, with_test=True)
        if not fm:
            row.update(status='🚫', gate='no_model'); return row
        X = fm['scaler'].transform(last[FEATURES].to_numpy(dtype=float).reshape(1, -1))
        pb = float(side_predict(fm['buy'],  X)[0]) if fm['buy']  else np.nan
        ps = float(side_predict(fm['sell'], X)[0]) if fm['sell'] else np.nan
        res = dict(p_buy=pb, p_sell=ps,
                   auc_buy=fm['buy']['auc']  if fm['buy']  else 0.0,
                   auc_sell=fm['sell']['auc'] if fm['sell'] else 0.0,
                   tp_pct=tp, sl_pct=sl, flow=fl, btc_trend=bt, btc_corr=cc, arima=ar)
        g, thr = gates(res, side)
        n_ok = sum(ok for _, ok in g)
        first_fail = next((name for name, ok in g if not ok), '—')
        p   = pb if side == 'long' else ps
        auc = res['auc_buy'] if side == 'long' else res['auc_sell']
        row.update(p=None if np.isnan(p) else round(p*100,1), auc=round(auc,3), n_ok=n_ok, gate=first_fail)
        if n_ok == 7:
            e = float(last['close'])
            row.update(status='✅', gate='—', entry=e,
                       tp=e*(1+tp) if side=='long' else e*(1-tp),
                       sl=e*(1-sl) if side=='long' else e*(1+sl))
        else:
            row.update(status='⏳' if n_ok == 6 else '❌')
        return row

    r = reasons.get(side, 'x')
    if r in WHY and r.startswith('arima'):
        row.update(status='⏳', gate='ARIMA', n_ok=6)
    else:
        row.update(status='❌', gate=WHY.get(r, r), n_ok=0)
    return row

# ---------- PAPER ----------
def paper_log(rows):
    dfp = pd.read_csv(PAPER) if os.path.exists(PAPER) else pd.DataFrame()
    have = set(dfp['id']) if len(dfp) else set()
    add = []
    for r in rows:
        if r['status'] != '✅': continue
        pid = f"{r['sym']}-{'long' if r['side']=='LONG' else 'short'}-{TF}-{r['ts']}"
        if pid in have: continue
        add.append(dict(id=pid, coin=r['coin'], symbol=r['sym'],
                        side='long' if r['side']=='LONG' else 'short',
                        entry=r['entry'], tp=r['tp'], sl=r['sl'],
                        p_pred=(r['p'] or 0)/100.0, auc=r['auc'] or 0,
                        entry_ts=r['ts'], tf=TF, horizon=HORIZON, status='open',
                        exit=None, exit_ts=None, pnl=None, reason=None, hold=None))
    if add:
        dfp = pd.concat([dfp, pd.DataFrame(add)], ignore_index=True)
        dfp.to_csv(PAPER, index=False)
    return dfp, len(add)

def paper_resolve(dfp):
    if not len(dfp): return dfp, 0
    out, closed_now = [], 0
    for _, r in dfp.iterrows():
        d = r.to_dict()
        if d['status'] != 'open': out.append(d); continue
        df = ohlcv(d['symbol'], d['tf'], 300)
        fut = df[df['timestamp'] > pd.Timestamp(d['entry_ts'])]; h = int(d['horizon'])
        if len(fut) == 0: out.append(d); continue
        win = fut.iloc[:h]; ep = rs = ets = hold = None
        for j, (_, rw) in enumerate(win.iterrows()):
            if d['side'] == 'long':
                if rw['low']  <= d['sl']: ep, rs = min(d['sl'], rw['open']), 'SL'
                elif rw['high'] >= d['tp']: ep, rs = d['tp'], 'TP'
            else:
                if rw['high'] >= d['sl']: ep, rs = max(d['sl'], rw['open']), 'SL'
                elif rw['low'] <= d['tp']: ep, rs = d['tp'], 'TP'
            if rs: ets, hold = rw['timestamp'], j+1; break
        if rs is None:
            if len(fut) >= h:
                ep, rs, ets, hold = win.iloc[-1]['close'], 'Hết kỳ', win.iloc[-1]['timestamp'], h
            else:
                out.append(d); continue
        dirn = 1 if d['side'] == 'long' else -1
        d.update(status='closed', exit=ep, exit_ts=str(ets), hold=hold, reason=rs,
                 pnl=(dirn*(ep-d['entry'])/d['entry'] - ROUND_TRIP_COST)*100)
        out.append(d); closed_now += 1
    dfp = pd.DataFrame(out); dfp.to_csv(PAPER, index=False)
    return dfp, closed_now

# ---------- BÁO CÁO DISCORD ----------
def build_report(rows, dfp, n_new):
    ok   = [r for r in rows if r['status'] == '✅']
    near = [r for r in rows if r['status'] == '⏳']
    bad  = sum(r['status'] == '❌' for r in rows)
    na   = sum(r['status'] == '🚫' for r in rows)
    L = []
    if ok:
        role = os.environ.get('DISCORD_ROLE')
        if role: L.append(f"<@&{role}>")
    L.append(f"**🗃️ TAB 7 — {TF}** | {datetime.now(timezone.utc):%d/%m %H:%M} UTC")
    L.append(f"Universe {len(rows)} | ✅ {len(ok)} | ⏳ {len(near)} | ❌ {bad} | 🚫 {na} | 🆕 paper {n_new}")
    if ok:
        L.append("**✅ VÀO ĐƯỢC NGAY:**")
        for r in ok:
            L.append(f"• `{r['coin']}` **{r['side']}** entry {r['entry']:.6g} | TP {r['tp']:.6g} | SL {r['sl']:.6g} "
                     f"| p {r['p']}% | AUC {r['auc']} | ARIMA {r['arima']} | flow {r['flow']}")
    if near:
        L.append("**⏳ GẦN ĐẠT (thiếu 1 cổng) — theo dõi:**")
        for r in sorted(near, key=lambda x: -x['n_ok'])[:15]:
            L.append(f"• `{r['coin']}` {r['side']} thiếu **{r['gate']}** | p {r['p'] if r['p'] is not None else '—'}% "
                     f"| flow {r['flow']} | ARIMA {r['arima']}")
    if not ok and not near:
        L.append("_Không coin nào đạt/gần đạt — đứng ngoài._")
    if len(dfp):
        c = dfp[dfp['status'] == 'closed']; o = int((dfp['status'] == 'open').sum())
        line = f"📓 Paper: mở {o} | đóng {len(c)}"
        if len(c):
            line += f" | win {100*(c['pnl']>0).mean():.0f}% | EV {c['pnl'].mean():+.2f}%"
        L.append(line)
    L.append("_Mở app → Tab 3 chọn coin trong danh sách ✅/⏳ để xem Phòng quyết định chi tiết._")
    return "\n".join(L)

# ---------- CHẠY ----------
tick = ex.fetch_tickers()
sp = {}
for s, t in tick.items():
    b, a = t.get('bid'), t.get('ask')
    if b and a and float(b) > 0:
        mid = (float(b)+float(a))/2
        sp[s] = (float(a)-float(b))/mid*100 if mid > 0 else None
uni = [s for s, t in tick.items()
       if s.endswith('-USDT') and (t.get('quoteVolume') or 0) >= MIN_VOL
       and (sp.get(s) is None or sp.get(s) <= MAX_SPREAD)]
uni = sorted(uni, key=lambda s: -tick[s]['quoteVolume'])[:MAX_COINS]
bctx = btc_ctx(TF)

rows = []
for s in uni:
    try:
        rows.append(eval_coin(s, tick[s]['quoteVolume'], sp.get(s), bctx))
    except Exception:
        rows.append(dict(coin=s.replace('-USDT',''), sym=s, status='🚫', side='—', gate='lỗi',
                         p=None, auc=None, flow=None, corr=None, arima='—',
                         entry=None, tp=None, sl=None, n_ok=0, ts=None,
                         vol_m=round(tick[s]['quoteVolume']/1e6,1), spread=sp.get(s)))
pd.DataFrame(rows).to_csv(UNIVERSE_CSV, index=False)

dfp, n_new = paper_log(rows)
dfp, _ = paper_resolve(dfp)
msg = build_report(rows, dfp, n_new)
discord(msg)
print(msg)
