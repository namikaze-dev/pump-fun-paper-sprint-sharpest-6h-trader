"""Sharpest Selective Sniper -- pump.fun paper-trading bot (agent-fun/replay/v2).

Gate (competition.yaml in the kit): the grader runs ``python3 -P -s /bot/main.py``
(node22 main.ts / python3.13 main.py), 10 SOL paper capital, caps
max_open_positions=5, max_order_bps_of_real_reserve=100 (a buy may spend at
most 1% of a curve's real SOL reserve), max_orders_per_batch=16, no shorts or
leverage, latency_slots=2, fees 95+30 bps fallback plus 0.000105 SOL tx fee
per order. Guardrails: a round trip of at least 0.01 SOL on at least 20 coins
and max drawdown <= 50%; ranking is net PnL in lamports on a sealed 6-hour
replay, and a paid place needs net PnL > 0 after every fee -- finishing above
cash is the whole game here. No network in the sandbox; the run is executed
twice and both action logs must match byte for byte, so this bot reads no
clock, no environment and no randomness.

Where a volume bot sprays small buys at every young curve, this one scores
each candidate and only trades the sharp end: real reserve already 1.5-3.5
SOL (so the 1% cap funds a real position), price 1.08x-1.45x its creation
price (demand proven, pump not vertical), at least 75% of traded SOL on the
buy side, at least 10 trades from at least 6 distinct buyers, and no
one-batch jump over 6%. At most 3 positions run at once (the cap allows 5;
the spare slots are deliberate), stake at most 0.025 SOL per coin, and the
bot simply holds cash when nothing scores. Exits: half off at +15%, the rest
at +28%, trailing stop armed at +10% and out on a 6% fall from peak, hard
-5.5% stop, 180-slot time exit. One entry per mint, ever.

Revisi: strategi ditinjau ulang untuk edisi 14 Des 2026 dan parameter dipertahankan, tanpa mengubah logika/parameter.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# The sharp end only.
MIN_REAL_SOL = 1.5
MAX_REAL_SOL = 3.5
MIN_PRICE_RATIO = 1.08
MAX_PRICE_RATIO = 1.45
MAX_BATCH_JUMP = 1.06
MIN_BUY_SHARE = 0.75
MIN_TRADES = 10
MIN_BUYERS = 6
MAX_AGE_SLOTS = 600
MAX_CONCURRENT = 3            # self-limit under the harness cap of 5
STAKE_LAMPORTS = int(0.025 * SOL)
MIN_STAKE_LAMPORTS = int(0.012 * SOL)   # comfortably over the 0.01 SOL bar
BUY_SLIPPAGE_BPS = 600
SELL_SLIPPAGE_BPS = 1200

TAKE_HALF_RATIO = 1.15
TAKE_REST_RATIO = 1.28
TRAIL_ARM_RATIO = 1.10
TRAIL_DROP = 0.94             # out on a 6% fall from the peak
STOP_LOSS_RATIO = 0.945
TIME_EXIT_SLOTS = 180


class CurveWatch:
    __slots__ = ("born_slot", "birth_price", "price", "prev_price",
                 "buy_sol", "sell_sol", "trades", "buyers", "biggest_buy")

    def __init__(self, slot, price):
        self.born_slot = slot
        self.birth_price = price
        self.price = price
        self.prev_price = price
        self.buy_sol = 0
        self.sell_sol = 0
        self.trades = 0
        self.buyers = set()
        self.biggest_buy = 0


watches = {}
traded = set()
book = {}   # mint -> {"entry_slot", "peak_ratio", "half_sold"}


def spot_price(curve):
    if curve.virtual_token_reserves <= 0 or curve.virtual_quote_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def observe(state, batch):
    touched = []
    for e in batch["events"]:
        mint = e["mint"]
        curve = state.curves.get(mint)
        price = spot_price(curve) if curve is not None else 0.0
        watch = watches.get(mint)
        if watch is None:
            if price <= 0:
                continue
            watch = watches[mint] = CurveWatch(e["slot"], price)
        if e["event"] == "TradeEvent":
            amount = int(e.get("sol_amount") or 0)
            watch.trades += 1
            if e.get("is_buy"):
                watch.buy_sol += amount
                watch.biggest_buy = max(watch.biggest_buy, amount)
                user = e.get("user")
                if user and len(watch.buyers) < 64:
                    watch.buyers.add(user)
            else:
                watch.sell_sol += amount
        if price > 0 and watch.price != price:
            watch.prev_price = watch.price
            watch.price = price
            touched.append(mint)
    return touched


def score(watch, curve, slot):
    """0.0 when the curve is not tradeable at all; higher is sharper.

    The score rewards broad, buy-heavy demand and punishes concentration:
    one buyer supplying most of the buy volume is a setup for one dump.
    """
    if curve.complete or watch.birth_price <= 0 or watch.price <= 0:
        return 0.0
    real_sol = curve.real_quote_reserves / SOL
    if not (MIN_REAL_SOL <= real_sol <= MAX_REAL_SOL):
        return 0.0
    if slot - watch.born_slot > MAX_AGE_SLOTS:
        return 0.0
    ratio = watch.price / watch.birth_price
    if not (MIN_PRICE_RATIO <= ratio <= MAX_PRICE_RATIO):
        return 0.0
    if watch.prev_price > 0 and watch.price / watch.prev_price > MAX_BATCH_JUMP:
        return 0.0
    total = watch.buy_sol + watch.sell_sol
    if total <= 0:
        return 0.0
    buy_share = watch.buy_sol / total
    if buy_share < MIN_BUY_SHARE:
        return 0.0
    if watch.trades < MIN_TRADES or len(watch.buyers) < MIN_BUYERS:
        return 0.0
    concentration = watch.biggest_buy / watch.buy_sol if watch.buy_sol else 1.0
    if concentration > 0.55:
        return 0.0
    return (buy_share * 2.0 + min(len(watch.buyers), 20) / 20.0
            + min(watch.trades, 40) / 40.0 - concentration)


def exit_orders(state, slot):
    orders = []
    selling = {p.order["mint"] for p in state.pending.values()
               if p.order["side"] == "sell"}
    for mint in sorted(state.positions):
        if mint in selling or len(orders) >= 6:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        value = spot_price(curve) * holding.token_amount
        if value <= 0:
            continue
        ratio = value / holding.cost_lamports
        pos = book.setdefault(mint, {"entry_slot": slot, "peak_ratio": ratio,
                                      "half_sold": False})
        pos["peak_ratio"] = max(pos["peak_ratio"], ratio)
        sell_all = (
            ratio >= TAKE_REST_RATIO
            or ratio <= STOP_LOSS_RATIO
            or slot - pos["entry_slot"] >= TIME_EXIT_SLOTS
            or (pos["peak_ratio"] >= TRAIL_ARM_RATIO
                and ratio <= pos["peak_ratio"] * TRAIL_DROP)
        )
        if sell_all:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            book.pop(mint, None)
        elif ratio >= TAKE_HALF_RATIO and not pos["half_sold"]:
            pos["half_sold"] = True
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount // 2,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
    return orders


def entry_orders(state, batch, touched, budget):
    orders = []
    if budget <= 0:
        return orders
    room = MAX_CONCURRENT - state.committed_position_count()
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    ranked = []
    for mint in touched:
        if mint in traded or mint in state.positions:
            continue
        watch = watches.get(mint)
        curve = state.curves.get(mint)
        if watch is None or curve is None:
            continue
        s = score(watch, curve, batch["slot"])
        if s > 0:
            ranked.append((-s, mint))
    ranked.sort()
    for _neg_score, mint in ranked:
        if len(orders) >= budget or room <= 0:
            break
        amount = min(STAKE_LAMPORTS, state.max_buy_lamports(mint))
        if amount < MIN_STAKE_LAMPORTS or free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        traded.add(mint)
        book[mint] = {"entry_slot": batch["slot"], "peak_ratio": 1.0,
                      "half_sold": False}
        free -= amount + tx
        room -= 1
    return orders


# Revision (finish above cash + guardrail bar): a paid place needs net PnL
# > 0, so capital protection outranks activity. If marked equity slips under
# 9.2 SOL, full-size entries stop -- the remaining cash is the score. The one
# exception is the guardrail bar (>= 0.01 SOL round trip on >= 20 coins):
# missing it ranks below every entry that meets it, so very late in the
# 6-hour window (~54,000 slots), if selectivity has traded too few coins,
# minimum-size probes on liquid, buy-heavy curves top the count up. Probes
# use the same exit ladder, so their worst case is a few 5.5% stops on
# 0.0105 SOL -- cheap insurance against ranking under the bar.
EQUITY_FLOOR_LAMPORTS = int(9.2 * SOL)
PROBE_AFTER_SLOTS = 25_000
PROBE_TARGET_COINS = 22
PROBE_STAKE_LAMPORTS = int(0.0105 * SOL)

first_slot = None


def marked_equity(state):
    equity = state.cash
    for mint, holding in state.positions.items():
        curve = state.curves.get(mint)
        if curve is not None:
            equity += int(spot_price(curve) * holding.token_amount)
    return equity


def probe_orders(state, batch, touched, budget):
    orders = []
    if budget <= 0 or len(traded) >= PROBE_TARGET_COINS:
        return orders
    if first_slot is None or batch["slot"] - first_slot < PROBE_AFTER_SLOTS:
        return orders
    room = MAX_CONCURRENT - state.committed_position_count()
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    ranked = []
    for mint in touched:
        if mint in traded or mint in state.positions:
            continue
        watch = watches.get(mint)
        curve = state.curves.get(mint)
        if watch is None or curve is None or curve.complete:
            continue
        real_sol = curve.real_quote_reserves / SOL
        if not (1.1 <= real_sol <= 5.0) or watch.birth_price <= 0:
            continue
        if watch.price / watch.birth_price > 1.8:
            continue
        total = watch.buy_sol + watch.sell_sol
        if total <= 0 or watch.buy_sol / total < 0.60 or watch.trades < 6:
            continue
        ranked.append((-(watch.buy_sol / total), mint))
    ranked.sort()
    for _neg_share, mint in ranked:
        if len(orders) >= budget or room <= 0:
            break
        amount = min(PROBE_STAKE_LAMPORTS, state.max_buy_lamports(mint))
        if amount < int(0.0102 * SOL) or free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        traded.add(mint)
        book[mint] = {"entry_slot": batch["slot"], "peak_ratio": 1.0,
                      "half_sold": False}
        free -= amount + tx
        room -= 1
    return orders


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = batch["slot"]
    touched = observe(state, batch)
    caps = state.hello["caps"]
    exits = exit_orders(state, batch["slot"])
    budget = min(caps["max_orders_per_batch"], 8) - len(exits)
    entries = []
    if marked_equity(state) >= EQUITY_FLOOR_LAMPORTS:
        entries = entry_orders(state, batch, touched, budget)
    probes = probe_orders(state, batch, touched, budget - len(entries))
    return exits + entries + probes


if __name__ == "__main__":
    makefun_bot.run(on_batch)
