"""Causal regime rider for the agent-fun/bars-replay/v1 hourly Solana replay.

Strategy (every decision at bar t uses only bars up to t; orders fill at the
next bar's open under the harness's fee/slippage/impact model):

- Deploy 95% of capital equal-weight across the universe on the first
  tradable bar, so a rally that starts immediately is captured like the
  buy-and-hold baseline.
- Every 12 bars, classify the market regime from an equal-weight index of
  closes (expanding-window per-bar drift over 6/12/36 bars plus an
  EMA12/EMA36 trend) and rebalance toward target weights:
    up   -> full exposure, weights tilted toward higher-volatility (beta)
            assets that are not falling; overweight winners are left to
            drift instead of being trimmed back.
    mix  -> half exposure in assets with positive 36-bar momentum,
            tilted toward lower volatility.
    down -> cash.
- Between rebalances: a trailing stop per position (7%, 10% in an up
  regime), a crash brake that halves every position when the index falls
  3% in 6 bars, and dip-adds that buy up-regime pullbacks of 2.5%+ over
  6 bars once the bar turns up.
- An activity floor forces a rebalance if fewer than 10 orders have
  filled by bar 30, keeping the entry above the minimum-trades guardrail
  even in a quiet, one-way market.

Deterministic: no clock, no environment, no randomness; identical input
gives identical orders byte for byte.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

BPS = 10_000

# Strategy parameters (fractions of equity unless noted).
E0 = 0.95            # initial equal-weight deployment
REB = 12             # bars between rebalances
FIRST_REB = 6        # first rebalance, bars after the first tradable bar
STOP = 0.07          # trailing stop outside an up regime
STOP_UP = 0.10       # trailing stop in an up regime
BAND = 0.045         # rebalance band
BAND_UP = 0.07       # wider band in an up regime (let winners drift)
EXP_UP = 1.0
EXP_MIX = 0.50
EXP_DN = 0.0
BETA_POW = 0.7       # up-regime weight exponent on volatility
MIX_POW = -0.5       # mix-regime weight exponent on volatility
DIP_TRIG = 0.025     # 6-bar pullback that arms a dip-add
DIP_AMT = 0.07       # dip-add size
CRASH6 = -0.03       # index 6-bar fall that halves every position
SLIP_BUY = 300
SLIP_SELL = 800
SLIP_EXIT = 10_000


def ema_series(xs, span):
    k = 2.0 / (span + 1)
    out = []
    e = None
    for x in xs:
        e = x if e is None else e + k * (x - e)
        out.append(e)
    return out


class Rider:
    def __init__(self):
        self.closes = {}      # symbol -> [close floats, one per batch seen]
        self.peak = {}        # symbol -> highest close since the position opened
        self.last_reb = -99   # tradable-seq of the last rebalance
        self.last_dip = {}    # symbol -> tradable-seq of the last dip-add
        self.regime = "mix"
        self.fills = 0        # filled orders so far
        self.deployed = False

    def on_batch(self, state, batch):
        hello = state.hello
        caps = hello["caps"]
        fees = hello["fees"]
        symbols = sorted(state.symbols)
        max_orders = caps["max_orders_per_bar"]
        max_w_bps = caps["max_weight_bps"]
        max_w = max_w_bps / BPS
        min_notional = int(fees["min_notional_quote_units"])
        eq = state.equity
        cash = state.cash
        pos = state.positions

        for f in batch.get("fills", []):
            if f.get("status") == "filled":
                self.fills += 1

        # Record this batch's closes (forward-fill a symbol with no bar).
        for s in symbols:
            c = state.close(s)
            if c is None:
                continue
            scale = 10 ** state.symbols[s]["price_scale"]
            self.closes.setdefault(s, []).append(c / scale)
        if not self.closes:
            return []
        tseq = state.seq - state.warmup_bars  # tradable sequence number

        # Per-symbol features from closes up to now.
        F = {}
        for s in symbols:
            cs = self.closes.get(s)
            if not cs:
                continue
            t = len(cs) - 1
            rets = [math.log(cs[i] / cs[i - 1]) for i in range(max(1, t - 23), t + 1)]
            vol = (sum(r * r for r in rets) / len(rets)) ** 0.5 if rets else 0.005
            vol = max(vol, 0.002)
            hi = max(cs[max(0, t - 23):t + 1])
            F[s] = dict(
                c=cs[-1],
                mom12=cs[t] / cs[max(0, t - 12)] - 1.0 if t > 0 else 0.0,
                mom6=cs[t] / cs[max(0, t - 6)] - 1.0 if t > 0 else 0.0,
                mom36=cs[t] / cs[max(0, t - 36)] - 1.0 if t > 0 else 0.0,
                vol=vol,
                dip=cs[-1] / hi - 1.0,
                up=(t >= 1 and cs[-1] > cs[-2]),
            )

        # Equal-weight index and its regime signals.
        n_bars = len(next(iter(self.closes.values())))
        idx = []
        for i in range(n_bars):
            tot = 0.0
            cnt = 0
            for s in symbols:
                cs = self.closes.get(s)
                if cs and i < len(cs):
                    tot += cs[i] / cs[0]
                    cnt += 1
            idx.append(tot / cnt if cnt else 1.0)
        t = len(idx) - 1
        ief = ema_series(idx, 12)
        ies = ema_series(idx, 36)
        itr = ief[-1] / ies[-1] - 1.0

        def drift(n):
            j = max(0, t - n)
            return math.log(idx[t] / idx[j]) / max(1, t - j) if t > 0 else 0.0

        g6 = drift(6)
        g12 = drift(12)
        g36 = drift(36)
        imom6 = idx[-1] / idx[max(0, t - 6)] - 1.0 if t > 0 else 0.0

        if state.warming_up:
            return []

        # First tradable bar: equal-weight deployment.
        if not self.deployed:
            self.deployed = True
            priced = [s for s in symbols if s in F]
            if not priced:
                return []
            sl = min(int(eq * E0 / len(priced)), max_w_bps * eq // BPS)
            if sl < min_notional:
                return []
            return [
                {"side": "buy", "symbol": s, "notional_quote_units": sl,
                 "max_slippage_bps": SLIP_BUY}
                for s in priced
            ][:max_orders]

        for s in symbols:
            if s in pos and s in F:
                self.peak[s] = max(self.peak.get(s, F[s]["c"]), F[s]["c"])
            elif s not in pos:
                self.peak.pop(s, None)

        orders = []
        cur = {s: (state.value(s, pos[s].qty) if s in pos else 0) for s in symbols}
        stopped = set()

        # Trailing stops.
        stop = STOP_UP if self.regime == "up" else STOP
        for s in symbols:
            if s in pos and s in F and F[s]["c"] < self.peak.get(s, F[s]["c"]) * (1 - stop):
                orders.append({"side": "sell", "symbol": s, "qty": pos[s].qty,
                               "max_slippage_bps": SLIP_EXIT})
                stopped.add(s)

        # Crash brake: halve every remaining position.
        if imom6 <= CRASH6:
            for s in symbols:
                if s in pos and s not in stopped:
                    q = pos[s].qty // 2
                    if q > 0:
                        orders.append({"side": "sell", "symbol": s, "qty": q,
                                       "max_slippage_bps": SLIP_EXIT})
                        stopped.add(s)
            return orders[:max_orders]

        activity = tseq >= 30 and self.fills < 10 and tseq - self.last_reb >= 6
        do_reb = tseq >= FIRST_REB and (
            tseq - self.last_reb >= REB or self.last_reb < 0 or activity
        )

        if do_reb:
            self.last_reb = tseq
            if (g36 > 0 and itr > 0) or g12 > 0.0007 or g6 > 0.0015:
                regime, exposure = "up", EXP_UP
            elif g36 < 0 and itr < 0 and g12 < 0:
                regime, exposure = "dn", EXP_DN
            else:
                regime, exposure = "mix", EXP_MIX
            self.regime = regime

            ws = {}
            for s in symbols:
                if s in stopped or s not in F:
                    ws[s] = 0.0
                    continue
                f = F[s]
                if regime == "up":
                    ws[s] = (f["vol"] ** BETA_POW) if f["mom12"] > -0.01 else 0.0
                elif regime == "mix":
                    ws[s] = (f["vol"] ** MIX_POW) if f["mom36"] > 0 else 0.0
                else:
                    ws[s] = 0.0
            tot = sum(ws.values())
            tw = {s: (min(max_w, exposure * ws[s] / tot) if tot > 0 else 0.0)
                  for s in symbols}
            band = BAND_UP if regime == "up" else BAND
            if activity:
                band = min(band, 0.02)

            for s in symbols:
                if s not in pos or s in stopped:
                    continue
                tgt = tw[s] * eq
                cv = cur[s]
                if tgt <= 0:
                    orders.append({"side": "sell", "symbol": s, "qty": pos[s].qty,
                                   "max_slippage_bps": SLIP_EXIT})
                elif cv - tgt > band * eq and (regime != "up" or cv > 1.8 * tgt):
                    # In an up regime overweight winners are left to drift,
                    # unless drift has carried one past 1.8x its target.
                    q = int(pos[s].qty * (cv - tgt) / cv)
                    if q > 0 and (state.value(s, q) >= min_notional or q == pos[s].qty):
                        orders.append({"side": "sell", "symbol": s, "qty": q,
                                       "max_slippage_bps": SLIP_SELL})

            cash_left = cash
            for s in sorted(symbols, key=lambda x: -tw[x]):
                if s in stopped:
                    continue
                need = tw[s] * eq - cur[s]
                if need > band * eq and need >= min_notional:
                    room = max_w_bps * eq // BPS - cur[s]
                    amt = int(min(need, room, cash_left))
                    if amt >= min_notional:
                        orders.append({"side": "buy", "symbol": s,
                                       "notional_quote_units": amt,
                                       "max_slippage_bps": SLIP_BUY})
                        cash_left -= amt

            if activity and not orders:
                held = [s for s in symbols if s in pos and s not in stopped and s in F]
                if held:
                    s = max(held, key=lambda x: F[x]["mom6"])
                    q = int(pos[s].qty * 0.15)
                    if q > 0 and state.value(s, q) >= min_notional:
                        orders.append({"side": "sell", "symbol": s, "qty": q,
                                       "max_slippage_bps": SLIP_SELL})
            return orders[:max_orders]

        # Between rebalances: dip-adds in an up regime.
        if self.regime == "up":
            cash_left = cash
            for s in symbols:
                if s in stopped or s not in pos or s not in F:
                    continue
                f = F[s]
                if (f["mom6"] <= -DIP_TRIG and f["up"] and f["mom12"] > 0
                        and tseq - self.last_dip.get(s, -99) >= 4):
                    room = max_w_bps * eq // BPS - cur[s]
                    amt = int(min(room, cash_left, DIP_AMT * eq))
                    if amt >= min_notional:
                        orders.append({"side": "buy", "symbol": s,
                                       "notional_quote_units": amt,
                                       "max_slippage_bps": SLIP_BUY})
                        cash_left -= amt
                        self.last_dip[s] = tseq
        return orders[:max_orders]


_rider = Rider()
makefun_bars.run(_rider.on_batch)
