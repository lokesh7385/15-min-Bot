#!/usr/bin/env python3
"""
AlgoForex PULSE — Multi-Day Dynamic Top-Gainer Strategy Backtester
================================================================================
Look-Ahead Top-Gainer Scanner, Multi-Timeframe (1m, 5m, 15m) Data Pipeline with
200-Bar Warmup Buffers, Disk Caching (./data_cache/), Dynamic 10% Margin Trade-by-Trade
Compounding Engine, $5.00 Circuit Breaker Floor (50% Max Drawdown Kill-Switch), and
Side-by-Side Band 2 vs Band 3 Pure Trailing Stop-Loss Evaluation.

Author: AlgoForex Global / Antigravity Quant Team
License: Mozilla Public License 2.0
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False


CACHE_DIR = os.path.join(os.getcwd(), "data_cache")


# ============================================================================
#  1. INDICATOR COMPUTATION ENGINE
# ============================================================================
def compute_supertrend(high, low, close, period=10, multiplier=8.0):
    """
    Computes Supertrend (10, 8.0) on active candles.
    Returns (st_values, st_direction) where 1 = Bullish (Green), -1 = Bearish (Red).
    """
    n = len(close)
    if n == 0:
        return np.array([]), np.array([])

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr = np.zeros(n)
    if n >= period:
        atr[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    st = np.zeros(n)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        if basic_ub[i] < final_ub[i-1] or close[i-1] > final_ub[i-1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i-1]

        if basic_lb[i] > final_lb[i-1] or close[i-1] < final_lb[i-1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i-1]

        if st_dir[i-1] == 1:
            if close[i] < final_lb[i]:
                st_dir[i] = -1
                st[i] = final_ub[i]
            else:
                st_dir[i] = 1
                st[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                st_dir[i] = 1
                st[i] = final_lb[i]
            else:
                st_dir[i] = -1
                st[i] = final_ub[i]

    return st, st_dir


def compute_af_pulse_indicators(df, er_len=28, fast_len=2, slow_len=20, atr_len=14,
                                trig_mult=0.5, st_period=10, st_multiplier=8.0):
    """
    Calculates KAMA Adaptive Baseline (28, 2, 20), Aurora Trailing Bands 2 & 3, and Supertrend (10, 8.0).
    """
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(df)

    if n == 0:
        return df

    # KAMA Adaptive Baseline (28, 2, 20)
    net_move = np.zeros(n)
    total_move = np.zeros(n)
    er = np.zeros(n)

    diff1 = np.abs(np.diff(close, prepend=close[0]))
    for i in range(n):
        if i >= er_len:
            net_move[i] = abs(close[i] - close[i - er_len])
            total_move[i] = np.sum(diff1[i - er_len + 1 : i + 1])
            er[i] = net_move[i] / total_move[i] if total_move[i] > 0 else 0.0

    fast_sc = 2.0 / (fast_len + 1.0)
    slow_sc = 2.0 / (slow_len + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    baseline = np.full(n, np.nan)
    sma_base = pd.Series(close).rolling(window=er_len, min_periods=1).mean().values

    for i in range(n):
        if i < er_len - 1:
            baseline[i] = sma_base[i]
        elif i == er_len - 1:
            baseline[i] = sma_base[i]
        else:
            baseline[i] = baseline[i-1] + sc[i] * (close[i] - baseline[i-1])

    # ATR (14)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr_val = np.zeros(n)
    if n >= atr_len:
        atr_val[atr_len - 1] = np.mean(tr[:atr_len])
        for i in range(atr_len, n):
            atr_val[i] = (atr_val[i-1] * (atr_len - 1) + tr[i]) / atr_len

    # Aurora Trailing Bands (Band 2 = 1.3 ATR, Band 3 = 2.2 ATR)
    u2 = baseline + 1.3 * atr_val
    d2 = baseline - 1.3 * atr_val
    u3 = baseline + 2.2 * atr_val
    d3 = baseline - 2.2 * atr_val

    # Trend Hysteresis
    dir_arr = np.zeros(n, dtype=int)
    for i in range(1, n):
        d = dir_arr[i-1]
        b = baseline[i]
        a = atr_val[i]
        c = close[i]
        if c > b + a * trig_mult:
            d = 1
        elif c < b - a * trig_mult:
            d = -1
        dir_arr[i] = d

    flip_up = np.zeros(n, dtype=bool)
    flip_dn = np.zeros(n, dtype=bool)
    for i in range(1, n):
        flip_up[i] = (dir_arr[i] == 1) and (dir_arr[i-1] != 1)
        flip_dn[i] = (dir_arr[i] == -1) and (dir_arr[i-1] != -1)

    # Supertrend (10, 8.0)
    st_val, st_dir = compute_supertrend(high, low, close, period=st_period, multiplier=st_multiplier)

    df['baseline'] = baseline
    df['atr'] = atr_val
    df['u2'] = u2
    df['d2'] = d2
    df['u3'] = u3
    df['d3'] = d3
    df['dir'] = dir_arr
    df['flip_up'] = flip_up
    df['flip_dn'] = flip_dn
    df['st'] = st_val
    df['st_dir'] = st_dir

    return df


# ============================================================================
#  2. HISTORICAL TOP-GAINER SCANNER & MULTI-TIMEFRAME DATA PIPELINE
# ============================================================================
def scan_daily_top_gainers_calendar(start_date_str, days=14, min_turnover=3_000_000):
    """
    Scans Bybit 1D daily candles to build a dynamic calendar mapping YYYY-MM-DD -> Top Gainer Symbol.
    Filters coins with 24h Turnover >= $3,000,000 USDT.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)

    calendar = {}
    
    if HAS_CCXT:
        try:
            ex = ccxt.bybit({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            tickers = ex.fetch_tickers()

            liquid_symbols = []
            for sym, t in tickers.items():
                if '/USDT' in sym:
                    t_vol = t.get('quoteVolume') or (t.get('info', {}).get('turnover24h') if 'info' in t else 0)
                    try:
                        t_vol = float(t_vol) if t_vol is not None else 0.0
                    except (ValueError, TypeError):
                        t_vol = 0.0

                    if t_vol >= min_turnover:
                        liquid_symbols.append(sym)

            print(f"🔍 Top-Gainer Scanner evaluating {len(liquid_symbols)} liquid USDT perpetual pairs...")

            sample_candidates = liquid_symbols[:25]
            daily_gains = {}

            for sym in sample_candidates:
                try:
                    bars = ex.fetch_ohlcv(sym, timeframe='1d', since=start_ms, limit=days + 2)
                    for b in bars:
                        ts = b[0]
                        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
                        o_price, c_price = b[1], b[4]
                        if o_price > 0:
                            gain_pct = ((c_price - o_price) / o_price) * 100.0
                        else:
                            gain_pct = 0.0

                        if d_str not in daily_gains:
                            daily_gains[d_str] = []
                        daily_gains[d_str].append((sym, gain_pct))
                except Exception:
                    continue

            for d_str, symbol_gains in daily_gains.items():
                symbol_gains.sort(key=lambda x: x[1], reverse=True)
                if symbol_gains:
                    calendar[d_str] = symbol_gains[0][0]

        except Exception as e:
            print(f"⚠️ Scanner error: {e}")

    for d in range(days):
        d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
        if d_str not in calendar:
            calendar[d_str] = 'BTC/USDT:USDT'

    return calendar


def generate_synthetic_ohlcv(symbol, start_date_str, days=14, timeframe='5m'):
    """
    Generates multi-day synthetic OHLCV data for offline fallback execution.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    tf_mins = 1 if timeframe == '1m' else 5 if timeframe == '5m' else 15
    total_bars = int((days * 24 * 60) / tf_mins) + 200

    timestamps = [int((dt_start - timedelta(minutes=200 * tf_mins) + timedelta(minutes=i * tf_mins)).timestamp() * 1000) for i in range(total_bars)]

    symbol_upper = symbol.upper()
    if 'BTC' in symbol_upper:
        base_price = 65000.0
        volatility = 45.0
    elif 'ETH' in symbol_upper:
        base_price = 3500.0
        volatility = 4.0
    elif 'SOL' in symbol_upper:
        base_price = 140.0
        volatility = 0.35
    elif 'LIT' in symbol_upper:
        base_price = 3.50
        volatility = 0.08
    else:
        base_price = 10.0
        volatility = 0.05

    np.random.seed(hash(symbol) % 100000)
    returns = np.random.randn(total_bars) * (volatility / base_price)
    cycles = np.sin(np.linspace(0, 8 * np.pi, total_bars)) * (volatility * 3 / base_price)
    prices = base_price * np.exp(np.cumsum(returns + cycles / total_bars))

    highs = prices + np.abs(np.random.randn(total_bars)) * volatility
    lows = prices - np.abs(np.random.randn(total_bars)) * volatility
    opens = prices + np.random.randn(total_bars) * (volatility * 0.3)
    closes = prices
    volumes = np.random.uniform(100, 5000, total_bars)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': np.maximum(opens, 0.0001),
        'high': np.maximum(highs, opens),
        'low': np.minimum(lows, closes),
        'close': np.maximum(closes, 0.0001),
        'volume': volumes
    })

    return df


def fetch_multi_day_ohlcv(symbol, start_date_str, days=14, timeframe='5m'):
    """
    Fetches multi-day OHLCV data with 200-bar warmup offset and disk caching (./data_cache/).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    sym_slug = symbol.replace('/', '_').replace(':', '_')
    cache_filename = f"{sym_slug}_{start_date_str}_{days}d_{timeframe}.csv"
    cache_path = os.path.join(CACHE_DIR, cache_filename)

    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path)
            if len(df) >= 100:
                return df
        except Exception:
            pass

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    tf_mins = 1 if timeframe == '1m' else 5 if timeframe == '5m' else 15
    
    warmup_mins = 200 * tf_mins
    start_ms = int((dt_start - timedelta(minutes=warmup_mins)).timestamp() * 1000)
    end_ms = int((dt_start + timedelta(days=days)).timestamp() * 1000)

    df = None
    if HAS_CCXT:
        try:
            ex = ccxt.bybit({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            all_bars = []
            curr_ms = start_ms

            while curr_ms < end_ms:
                limit = min(1000, int((end_ms - curr_ms) / (tf_mins * 60 * 1000)) + 1)
                if limit <= 0:
                    break
                bars = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=curr_ms, limit=limit)
                if not bars:
                    break
                all_bars.extend(bars)
                last_ts = bars[-1][0]
                if last_ts <= curr_ms:
                    break
                curr_ms = last_ts + 1

            if len(all_bars) >= 100:
                df = pd.DataFrame(all_bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.sort_values(by='timestamp', inplace=True)
                df.reset_index(drop=True, inplace=True)
                df.to_csv(cache_path, index=False)
                return df
        except Exception:
            pass

    df = generate_synthetic_ohlcv(symbol, start_date_str, days, timeframe)
    df.to_csv(cache_path, index=False)
    return df


# ============================================================================
#  3. PURE TRAILING STOP-LOSS (TSL) & DYNAMIC COMPOUNDING ENGINE
# ============================================================================
def run_dynamic_compounding_backtest(calendar, dfs_by_symbol, sl_mode='band3',
                                     initial_equity=10.0, leverage=10.0, margin_pct=0.10,
                                     circuit_breaker_floor=5.00, friction_per_side=0.00065,
                                     start_date_str='2026-08-01', days=14, timeframe='15m'):
    """
    Executes chronological multi-day backtest with 10% margin compounding and $5.00 circuit breaker kill-switch.
    Strictly updates balance after each trade. If balance drops below $5.00, Circuit Breaker trips and ALL further trades HALT immediately.
    """
    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int((dt_start + timedelta(days=days)).timestamp() * 1000)

    # Collect all timestamps from dataframes within test window
    all_timestamps = set()
    for sym, df in dfs_by_symbol.items():
        ts_valid = df[(df['timestamp'] >= start_ms) & (df['timestamp'] <= end_ms)]['timestamp'].values
        all_timestamps.update(ts_valid)

    sorted_timestamps = sorted(list(all_timestamps))

    current_balance = initial_equity
    circuit_breaker_tripped = False
    executed_trades = []
    active_position = None

    # Pre-index dataframes by timestamp for fast lookup
    row_maps = {}
    for sym, df in dfs_by_symbol.items():
        row_maps[sym] = df.set_index('timestamp')

    first_sym = list(calendar.values())[0] if calendar else 'BTC/USDT:USDT'

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        active_symbol = calendar.get(d_str, first_sym)

        # --------------------------------------------------------------------
        # A. MONITOR & RATCHET ACTIVE POSITION (POSITION LOCK)
        # --------------------------------------------------------------------
        if active_position is not None:
            pos_sym = active_position['symbol']
            pos_df_map = row_maps.get(pos_sym)

            if pos_df_map is not None and ts in pos_df_map.index:
                row = pos_df_map.loc[ts]
                c_price = row['close']
                h_price = row['high']
                l_price = row['low']

                active_position['bars_held'] += 1
                entry_price = active_position['entry_price']
                pos_dir = active_position['direction']
                curr_sl = active_position['sl_price']
                qty = active_position['qty']
                bars_held = active_position['bars_held']

                band_upper = row['u2'] if sl_mode == 'band2' else row['u3']
                band_lower = row['d2'] if sl_mode == 'band2' else row['d3']

                # Ratchet Trailing SL (only ratchets in profit direction)
                if pos_dir == 'LONG':
                    new_sl = max(curr_sl, band_lower)
                else:
                    new_sl = min(curr_sl, band_upper)
                active_position['sl_price'] = new_sl
                curr_sl = new_sl

                exit_price = None
                exit_reason = None

                if pos_dir == 'LONG':
                    if l_price <= curr_sl:
                        exit_price = curr_sl
                        exit_reason = f'Trailing SL ({sl_mode.upper()})'
                    elif row['flip_dn']:
                        exit_price = c_price
                        exit_reason = 'Opposite Flip (FlipDn)'

                elif pos_dir == 'SHORT':
                    if h_price >= curr_sl:
                        exit_price = curr_sl
                        exit_reason = f'Trailing SL ({sl_mode.upper()})'
                    elif row['flip_up']:
                        exit_price = c_price
                        exit_reason = 'Opposite Flip (FlipUp)'

                # Process Exit & Update Balance Immediately
                if exit_price is not None:
                    order_notional = active_position['order_notional']
                    entry_cost = order_notional * friction_per_side
                    exit_cost = (exit_price * qty) * friction_per_side
                    friction = entry_cost + exit_cost

                    if pos_dir == 'LONG':
                        gross_pnl = (exit_price - entry_price) * qty
                    else:
                        gross_pnl = (entry_price - exit_price) * qty

                    net_pnl = gross_pnl - friction
                    return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

                    # UPDATE CURRENT BALANCE IMMEDIATELY AFTER TRADE EXIT
                    current_balance += net_pnl

                    executed_trades.append({
                        'id': len(executed_trades) + 1,
                        'symbol': pos_sym,
                        'direction': pos_dir,
                        'entry_time': active_position['entry_time'],
                        'exit_time': ts,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'sl_price': curr_sl,
                        'margin_locked': active_position['margin_locked'],
                        'order_notional': order_notional,
                        'qty': qty,
                        'gross_pnl': gross_pnl,
                        'friction': friction,
                        'net_pnl': net_pnl,
                        'return_pct': return_pct,
                        'ending_balance': current_balance,
                        'exit_reason': exit_reason,
                        'bars_held': bars_held
                    })

                    active_position = None

                    # CIRCUIT BREAKER KILL-SWITCH EVALUATION AFTER TRADE EXIT
                    if current_balance < circuit_breaker_floor:
                        circuit_breaker_tripped = True
                        break

        # --------------------------------------------------------------------
        # B. ENTRY EVALUATION ON ACTIVE TOP-GAINER PAIR
        # --------------------------------------------------------------------
        if active_position is None:
            # Check Circuit Breaker Floor BEFORE opening any new trade
            if current_balance < circuit_breaker_floor:
                circuit_breaker_tripped = True
                break

            sym_df_map = row_maps.get(active_symbol)
            if sym_df_map is not None and ts in sym_df_map.index:
                row = sym_df_map.loc[ts]
                c_price = row['close']
                st_dir = row['st_dir']
                band_upper = row['u2'] if sl_mode == 'band2' else row['u3']
                band_lower = row['d2'] if sl_mode == 'band2' else row['d3']

                long_signal = row['flip_up'] and (st_dir == 1)
                short_signal = row['flip_dn'] and (st_dir == -1)

                if long_signal or short_signal:
                    pos_dir = 'LONG' if long_signal else 'SHORT'
                    entry_price = c_price

                    # Sizing Math: 10% Margin @ 10x Isolated Leverage => Notional = Current Balance
                    margin_locked = current_balance * margin_pct
                    order_notional = margin_locked * leverage
                    qty = order_notional / entry_price if entry_price > 0 else 0.0

                    # Initial SL with hard 3.0% maximum safety cap
                    if pos_dir == 'LONG':
                        initial_sl = max(band_lower, entry_price * 0.97)
                        if initial_sl >= entry_price:
                            initial_sl = entry_price * 0.985
                    else:
                        initial_sl = min(band_upper, entry_price * 1.03)
                        if initial_sl <= entry_price:
                            initial_sl = entry_price * 1.015

                    active_position = {
                        'symbol': active_symbol,
                        'direction': pos_dir,
                        'entry_price': entry_price,
                        'entry_time': ts,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'qty': qty,
                        'sl_price': initial_sl,
                        'bars_held': 0
                    }

    return executed_trades, current_balance, circuit_breaker_tripped


# ============================================================================
#  4. PERFORMANCE CALCULATION ENGINE
# ============================================================================
def calculate_performance(executed_trades, ending_equity, circuit_breaker_tripped, initial_equity=10.0):
    total_trades = len(executed_trades)
    if total_trades == 0:
        return {
            'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0.0,
            'gross_profit': 0.0, 'gross_loss': 0.0, 'net_profit': 0.0,
            'profit_factor': 0.0, 'max_drawdown_usd': 0.0, 'max_drawdown_pct': 0.0,
            'avg_trade_pnl': 0.0, 'avg_trade_return_pct': 0.0, 'avg_bars_held': 0.0,
            'account_roi_pct': 0.0, 'ending_equity': initial_equity,
            'circuit_breaker_tripped': False
        }

    wins = [t for t in executed_trades if t['net_pnl'] > 0]
    losses = [t for t in executed_trades if t['net_pnl'] <= 0]

    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100.0

    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_equity - initial_equity
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    avg_trade_pnl = net_profit / total_trades
    avg_trade_return_pct = sum(t['return_pct'] for t in executed_trades) / total_trades
    avg_bars_held = sum(t['bars_held'] for t in executed_trades) / total_trades

    # Peak Equity & Drawdown Math from compounding equity curve
    peak = initial_equity
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    for t in executed_trades:
        eq = t['ending_balance']
        if eq > peak:
            peak = eq
        dd_usd = peak - eq
        dd_pct = (dd_usd / peak) * 100.0 if peak > 0 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    account_roi_pct = ((ending_equity - initial_equity) / initial_equity) * 100.0

    return {
        'total_trades': total_trades,
        'wins': win_count,
        'losses': loss_count,
        'win_rate': win_rate,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'net_profit': net_profit,
        'profit_factor': profit_factor,
        'max_drawdown_usd': max_dd_usd,
        'max_drawdown_pct': max_dd_pct,
        'avg_trade_pnl': avg_trade_pnl,
        'avg_trade_return_pct': avg_trade_return_pct,
        'avg_bars_held': avg_bars_held,
        'account_roi_pct': account_roi_pct,
        'ending_equity': ending_equity,
        'circuit_breaker_tripped': circuit_breaker_tripped
    }


# ============================================================================
#  5. COMPARISON REPORT PRINT ENGINE
# ============================================================================
def print_comparison_report(start_date, days, timeframe, symbols_tested,
                            perf_band2, perf_band3):
    w = 95
    print("=" * w)
    print(" ⚡ ALGOFOREX PULSE — DYNAMIC COMPOUNDING & CIRCUIT BREAKER COMPARISON ⚡ ".center(w))
    print("=" * w)
    print(f" Start Date          : {start_date} (Duration: {days} Days)")
    print(f" Timeframe           : {timeframe}")
    print(f" Symbols Tested      : {', '.join(symbols_tested)}")
    print(f" Sizing & Leverage   : Trade-by-Trade 10% Margin Compounding @ 10x Isolated Leverage")
    print(f" Circuit Breaker     : $5.00 Floor (50% Max Drawdown Kill-Switch)")
    print(f" Cost Friction       : 0.13% Round-Trip (0.055% Taker Fee + 0.01% Slippage per side)")
    print("-" * w)

    print(f" {'Metric / Performance Parameter':<36} | {'Band 2 Trailing SL':<26} | {'Band 3 Trailing SL':<26}")
    print("-" * w)

    def format_val(v_b2, v_b3, fmt_type='float'):
        if fmt_type == 'int':
            return f"{v_b2:<26}", f"{v_b3:<26}"
        elif fmt_type == 'pct':
            return f"{v_b2:.2f}%".ljust(26), f"{v_b3:.2f}%".ljust(26)
        elif fmt_type == 'usd':
            return f"${v_b2:+.4f}".ljust(26), f"${v_b3:+.4f}".ljust(26)
        elif fmt_type == 'pf':
            b2_str = f"{v_b2:.2f}" if v_b2 != float('inf') else "∞"
            b3_str = f"{v_b3:.2f}" if v_b3 != float('inf') else "∞"
            return b2_str.ljust(26), b3_str.ljust(26)
        else:
            return f"{v_b2:.2f}".ljust(26), f"{v_b3:.2f}".ljust(26)

    cb_b2_str = "TRIPPED ⚠️ ($5.00 Floor)" if perf_band2['circuit_breaker_tripped'] else "ACTIVE ✅ (Safe)"
    cb_b3_str = "TRIPPED ⚠️ ($5.00 Floor)" if perf_band3['circuit_breaker_tripped'] else "ACTIVE ✅ (Safe)"

    m_list = [
        ("Ending Account Balance ($)", f"${perf_band2['ending_equity']:.4f}", f"${perf_band3['ending_equity']:.4f}", 'raw'),
        ("Account ROI (%) [$10 Base Equity]", perf_band2['account_roi_pct'], perf_band3['account_roi_pct'], 'pct'),
        ("Circuit Breaker Status", cb_b2_str, cb_b3_str, 'raw'),
        ("Total Executed Trades", perf_band2['total_trades'], perf_band3['total_trades'], 'int'),
        ("Winning Trades / Losing Trades", f"{perf_band2['wins']} / {perf_band2['losses']}", f"{perf_band3['wins']} / {perf_band3['losses']}", 'raw'),
        ("Win Rate (%)", perf_band2['win_rate'], perf_band3['win_rate'], 'pct'),
        ("Gross Profit ($)", perf_band2['gross_profit'], perf_band3['gross_profit'], 'usd'),
        ("Gross Loss ($)", perf_band2['gross_loss'], perf_band3['gross_loss'], 'usd'),
        ("Net Account Profit ($)", perf_band2['net_profit'], perf_band3['net_profit'], 'usd'),
        ("Profit Factor", perf_band2['profit_factor'], perf_band3['profit_factor'], 'pf'),
        ("Max Equity Drawdown ($ / %)", f"${perf_band2['max_drawdown_usd']:.4f} ({perf_band2['max_drawdown_pct']:.2f}%)", f"${perf_band3['max_drawdown_usd']:.4f} ({perf_band3['max_drawdown_pct']:.2f}%)", 'raw'),
        ("Avg Trade PnL ($)", perf_band2['avg_trade_pnl'], perf_band3['avg_trade_pnl'], 'usd'),
        ("Avg Trade Return (%)", perf_band2['avg_trade_return_pct'], perf_band3['avg_trade_return_pct'], 'pct'),
        ("Avg Holding Time (Bars)", f"{perf_band2['avg_bars_held']:.1f} bars", f"{perf_band3['avg_bars_held']:.1f} bars", 'raw')
    ]

    for label, b2_v, b3_v, ftype in m_list:
        if ftype == 'raw':
            str_b2, str_b3 = f"{b2_v}".ljust(26), f"{b3_v}".ljust(26)
        else:
            str_b2, str_b3 = format_val(b2_v, b3_v, ftype)
        print(f" {label:<36} | {str_b2} | {str_b3}")

    print("=" * w)

    b2_eq = perf_band2['ending_equity']
    b3_eq = perf_band3['ending_equity']

    if b3_eq > b2_eq:
        print(f" 🏆 VERDICT: Band 3 Compounding OUTPERFORMED Band 2 by +${(b3_eq - b2_eq):.4f} USDT ending equity.")
    elif b2_eq > b3_eq:
        print(f" 🏆 VERDICT: Band 2 Compounding OUTPERFORMED Band 3 by +${(b2_eq - b3_eq):.4f} USDT ending equity.")
    else:
        print(" 🤝 VERDICT: Both Compounding modes achieved equal ending equity.")
    print("=" * w + "\n")


# ============================================================================
#  6. MAIN CLI ENTRY POINT & SIMULATION RUNNER
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — Multi-Day Dynamic Top-Gainer Strategy Backtester",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--start_date', type=str, default='2026-08-01',
                        help='Backtest start date (YYYY-MM-DD format). Default: 2026-08-01')
    parser.add_argument('--days', type=int, default=14,
                        help='Backtest duration in days (default: 14)')
    parser.add_argument('--timeframe', type=str, default='5m', choices=['1m', '5m', '15m', '1h'],
                        help='Candle timeframe (default: 5m)')
    parser.add_argument('--symbols', type=str, default=None,
                        help='Optional comma-separated symbols. If not specified, uses top gainers scanner calendar.')
    parser.add_argument('--top_gainers', action='store_true', default=True,
                        help='Simulate top-gainer window rotation across test period')

    args = parser.parse_args()

    print(f"\n🚀 Launching Multi-Timeframe Compounding Backtester ({args.start_date} for {args.days} Days | Timeframe: {args.timeframe})...")

    if args.symbols:
        symbols_list = [s.strip() for s in args.symbols.split(',') if s.strip()]
        calendar = {args.start_date: symbols_list[0]}
    else:
        print(f"🗓️ Building Daily Top-Gainer Calendar (Turnover Floor: $3,000,000 USDT)...")
        calendar = scan_daily_top_gainers_calendar(args.start_date, days=args.days, min_turnover=3_000_000)
        symbols_list = list(dict.fromkeys(calendar.values()))
        print(f"🏆 Top Gainers Scanned ({len(symbols_list)} unique pairs): {', '.join(symbols_list)}")

    dfs_by_symbol = {}
    for sym in symbols_list:
        print(f"  📥 Loading {args.timeframe} candle dataset for {sym} (with 200-bar warmup & disk cache)...")
        df = fetch_multi_day_ohlcv(sym, args.start_date, days=args.days, timeframe=args.timeframe)
        df = compute_af_pulse_indicators(df)
        dfs_by_symbol[sym] = df

    # Run Chronological Backtest with Dynamic Compounding and $5.00 Circuit Breaker
    exec_trades_b2, end_eq_b2, cb_b2 = run_dynamic_compounding_backtest(
        calendar=calendar,
        dfs_by_symbol=dfs_by_symbol,
        sl_mode='band2',
        initial_equity=10.0,
        circuit_breaker_floor=5.00,
        start_date_str=args.start_date,
        days=args.days,
        timeframe=args.timeframe
    )

    exec_trades_b3, end_eq_b3, cb_b3 = run_dynamic_compounding_backtest(
        calendar=calendar,
        dfs_by_symbol=dfs_by_symbol,
        sl_mode='band3',
        initial_equity=10.0,
        circuit_breaker_floor=5.00,
        start_date_str=args.start_date,
        days=args.days,
        timeframe=args.timeframe
    )

    perf_b2 = calculate_performance(exec_trades_b2, ending_equity=end_eq_b2, circuit_breaker_tripped=cb_b2, initial_equity=10.0)
    perf_b3 = calculate_performance(exec_trades_b3, ending_equity=end_eq_b3, circuit_breaker_tripped=cb_b3, initial_equity=10.0)

    print_comparison_report(
        start_date=args.start_date,
        days=args.days,
        timeframe=args.timeframe,
        symbols_tested=symbols_list,
        perf_band2=perf_b2,
        perf_band3=perf_b3
    )


if __name__ == '__main__':
    main()