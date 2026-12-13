"""Pump.fun 6h Sharpest Paper Replay -- selective sniper bot.

Strategy summary (paper trading only, deterministic, no clock/env/random):

Entry -- a coin is bought only when every filter below holds at decision time:
  * real SOL reserve of the bonding curve between 1.5 and 3.5 SOL
    (early enough to still move, deep enough that our order is not the market);
  * spot price between 1.08x and 1.45x the creation price
    (proven upward drift, but not already parabolic);
  * at least 75% of the SOL traded so far was on the buy side;
  * at least 10 trades from at least 6 distinct buyers
    (broad interest, not one wallet painting the tape);
  * no single batch ever moved the price by more than 6%
    (a one-batch jump smells like a bundle / sniper dump setup);
  * coin age at most 600 slots since its CreateEvent.
Candidates passing all filters are ranked by a deterministic score
(buy-side dominance, trade count, buyer breadth, distance from the ideal
1.20x entry multiple) and bought best-first. If nothing passes, the bot
simply holds cash -- sitting out is a position.

Sizing / risk caps:
  * at most 3 positions open at once (harness cap is 5; we stay under it);
  * stake at most 0.025 SOL per coin, at least 0.012 SOL, and never above
    the harness per-order cap of 1% of the curve's real SOL reserve;
  * buy slippage tolerance 600 bps, sell slippage tolerance 1200 bps;
  * one entry per mint, ever (a rejected order is not an entry and frees
    the mint again; a filled position permanently retires the mint).

Exits (price relative to the price first observed for the filled position):
  * sell half at +15%, sell the remainder at +28%;
  * trailing stop: once the peak is at least +10%, exit everything if the
    price falls 6% below that peak;
  * hard stop at -5.5%;
  * time exit after 180 slots regardless of PnL.

The 0.012 SOL minimum stake keeps every round trip above the 0.01 SOL
guardrail floor, and the tight filters plus the 3-position cap are aimed at
the <=50% max-drawdown guardrail while still trading enough distinct coins.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

LAMPORTS = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_REAL_RESERVE = int(1.5 * LAMPORTS)   # 1.5 SOL of real reserve, minimum
MAX_REAL_RESERVE = int(3.5 * LAMPORTS)   # 3.5 SOL of real reserve, maximum
MIN_PRICE_RATIO = 1.08                   # vs creation price
MAX_PRICE_RATIO = 1.45                   # vs creation price
IDEAL_PRICE_RATIO = 1.20                 # scoring sweet spot inside the band
MIN_BUY_SOL_SHARE = 0.75                 # >=75% of traded SOL on the buy side
MIN_TRADES = 10                          # at least 10 trades seen
MIN_BUYERS = 6                           # from at least 6 distinct buyers
MAX_BATCH_JUMP = 0.06                    # no one-batch price jump over 6%
MAX_AGE_SLOTS = 600                      # entry only within 600 slots of creation
MAX_STALE_SLOTS = 30                     # skip candidates whose reserves are stale:
                                         # a price last touched >30 slots ago may no
                                         # longer reflect the curve we would fill on,
                                         # and with 2-slot latency the 600 bps buy
                                         # slippage budget is better spent on live flow

# --- sizing ------------------------------------------------------------------
MAX_OPEN_POSITIONS = 3                   # our own cap, under the harness cap of 5
MAX_STAKE = int(0.025 * LAMPORTS)        # 0.025 SOL per coin, maximum
MIN_STAKE = int(0.012 * LAMPORTS)        # 0.012 SOL per coin, minimum
BUY_SLIPPAGE_BPS = 600
SELL_SLIPPAGE_BPS = 1200

# --- exits -------------------------------------------------------------------
TAKE_PROFIT_1 = 0.15                     # sell half at +15%
TAKE_PROFIT_2 = 0.28                     # sell the rest at +28%
TRAIL_ARM = 0.10                         # trailing stop arms at +10% peak
TRAIL_DROP = 0.06                        # exit 6% below the peak once armed
HARD_STOP = -0.055                       # hard stop at -5.5%
TIME_EXIT_SLOTS = 180                    # flat after 180 slots, win or lose

# --- mutable bot state (all deterministic, rebuilt from the batch stream) ----
_stats = {}          # mint -> {"trades": int, "buy_sol": int, "total_sol": int, "buyers": set}
_creation_price = {}  # mint -> price at CreateEvent (quote per token, float)
_last_price = {}     # mint -> latest price observed from its trade events
_prev_real = {}      # mint -> real_quote_reserves after its previous event
_jumped = set()      # mints that ever had a >6% single-batch price jump
_entered = set()     # mints we have entered (one entry per mint, ever)
_positions = {}      # mint -> {"entry_slot", "entry_price", "peak", "tp1_done"}
_order_kinds = {}    # client_id -> (mint, kind) for orders we sent
_order_counter = 0


def _price(virtual_quote, virtual_token):
    """Spot price in lamports per token unit, or 0.0 when reserves are unusable."""
    if virtual_token <= 0 or virtual_quote <= 0:
        return 0.0
    return virtual_quote / virtual_token


def _curve_price(curve):
    return _price(curve.virtual_quote_reserves, curve.virtual_token_reserves)


def _next_client_id():
    global _order_counter
    _order_counter += 1
    return "b%d" % _order_counter


def _event_sol_amount(event, reserve_delta):
    """SOL size of a trade event in lamports, tolerant of field naming.

    The harness renames pump.fun's sol_* fields to quote_* in reserve fields;
    the traded amount may arrive under either naming. When no amount field is
    present at all, fall back to the absolute change in real SOL reserve,
    which is exactly the SOL that crossed the curve on that trade.
    """
    for key in ("sol_amount", "quote_amount", "sol_lamports", "quote_lamports",
                "amount_sol", "lamports"):
        value = event.get(key)
        if value is not None:
            try:
                return abs(int(value))
            except (TypeError, ValueError):
                pass
    return abs(reserve_delta)


def _event_is_buy(event, reserve_delta):
    """True for a buy trade, from the explicit flag when present.

    Falls back to the sign of the real-reserve change: buys push SOL into
    the curve (reserve up), sells pull it out (reserve down).
    """
    flag = event.get("is_buy")
    if flag is None:
        flag = event.get("isBuy")
    if isinstance(flag, bool):
        return flag
    side = event.get("side")
    if side in ("buy", "sell"):
        return side == "buy"
    return reserve_delta > 0


def _event_buyer(event):
    for key in ("user", "trader", "buyer", "wallet", "maker"):
        value = event.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _process_fills(batch):
    """Undo tentative state for orders the market rejected.

    A rejected buy never became an entry, so the mint is freed for a later
    attempt while it still qualifies. A rejected first take-profit re-arms
    the +15% half-sale instead of silently skipping it forever.
    """
    for fill in batch.get("fills", []):
        kind_info = _order_kinds.pop(fill.get("client_id"), None)
        if kind_info is None:
            continue
        mint, kind = kind_info
        if fill.get("status") != "rejected":
            continue
        if kind == "buy":
            _entered.discard(mint)
        elif kind == "tp1" and mint in _positions:
            _positions[mint]["tp1_done"] = False


def _process_events(batch):
    """Fold this batch's events into per-mint statistics and jump detection.

    A "batch jump" is the price move from the start of the batch to the end
    of it for one mint (creation price counts as the start for a mint born
    inside the batch). Any mint that ever jumps more than 6% in one batch
    is permanently disqualified from entry.
    """
    batch_start_price = {}
    for event in batch.get("events", []):
        mint = event.get("mint")
        if not isinstance(mint, str):
            continue
        kind = event.get("event")
        if mint not in batch_start_price:
            batch_start_price[mint] = _last_price.get(mint)
        if kind == "CreateEvent":
            price = _price(int(event.get("virtual_quote_reserves", 0)),
                           int(event.get("virtual_token_reserves", 0)))
            if price > 0:
                _creation_price[mint] = price
                _last_price[mint] = price
                if batch_start_price[mint] is None:
                    batch_start_price[mint] = price
            _prev_real[mint] = int(event.get("real_quote_reserves", 0))
            _stats.setdefault(mint, {"trades": 0, "buy_sol": 0,
                                     "total_sol": 0, "buyers": set()})
        elif kind == "TradeEvent":
            real_now = int(event.get("real_quote_reserves", 0))
            reserve_delta = real_now - _prev_real.get(mint, real_now)
            _prev_real[mint] = real_now
            amount = _event_sol_amount(event, reserve_delta)
            is_buy = _event_is_buy(event, reserve_delta)
            stats = _stats.setdefault(mint, {"trades": 0, "buy_sol": 0,
                                             "total_sol": 0, "buyers": set()})
            stats["trades"] += 1
            stats["total_sol"] += amount
            if is_buy:
                stats["buy_sol"] += amount
                buyer = _event_buyer(event)
                if buyer is not None:
                    stats["buyers"].add(buyer)
            price = _price(int(event.get("virtual_quote_reserves", 0)),
                           int(event.get("virtual_token_reserves", 0)))
            if price > 0:
                _last_price[mint] = price
    for mint, start_price in batch_start_price.items():
        end_price = _last_price.get(mint)
        if start_price and end_price:
            if abs(end_price / start_price - 1.0) > MAX_BATCH_JUMP:
                _jumped.add(mint)


def _sell_order(mint, token_amount, kind):
    client_id = _next_client_id()
    _order_kinds[client_id] = (mint, kind)
    return {"side": "sell", "client_id": client_id, "mint": mint,
            "token_amount": int(token_amount),
            "max_slippage_bps": SELL_SLIPPAGE_BPS}


def _exit_orders(state):
    """Decide exits for every held position; at most one sell per mint."""
    orders = []
    pending_sell_mints = {p.order["mint"] for p in state.pending.values()
                          if p.order["side"] == "sell"}
    # Retire bookkeeping for positions that are fully closed.
    for mint in list(_positions):
        if mint not in state.positions and mint not in pending_sell_mints:
            del _positions[mint]
    for mint in sorted(state.positions):
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or mint in pending_sell_mints:
            continue
        price = _curve_price(curve)
        if price <= 0:
            continue
        meta = _positions.get(mint)
        if meta is None:
            # First sight of the filled position: anchor entry price/slot here.
            meta = {"entry_slot": state.slot, "entry_price": price,
                    "peak": price, "tp1_done": False}
            _positions[mint] = meta
        if price > meta["peak"]:
            meta["peak"] = price
        entry_price = meta["entry_price"]
        if entry_price <= 0:
            continue
        gain = price / entry_price - 1.0
        peak_gain = meta["peak"] / entry_price - 1.0
        age = state.slot - meta["entry_slot"]
        if gain <= HARD_STOP:
            orders.append(_sell_order(mint, holding.token_amount, "stop"))
        elif age >= TIME_EXIT_SLOTS:
            orders.append(_sell_order(mint, holding.token_amount, "time"))
        elif gain >= TAKE_PROFIT_2:
            orders.append(_sell_order(mint, holding.token_amount, "tp2"))
        elif peak_gain >= TRAIL_ARM and price <= meta["peak"] * (1.0 - TRAIL_DROP):
            orders.append(_sell_order(mint, holding.token_amount, "trail"))
        elif gain >= TAKE_PROFIT_1 and not meta["tp1_done"]:
            half = holding.token_amount // 2
            if half > 0:
                meta["tp1_done"] = True
                orders.append(_sell_order(mint, half, "tp1"))
            else:
                orders.append(_sell_order(mint, holding.token_amount, "tp1"))
    return orders


def _candidate_score(stats, price_ratio):
    """Deterministic ranking score for a coin that already passed all filters.

    Buy-side dominance is worth up to 40, trade count up to 20, distinct
    buyer breadth up to 20, and closeness to the ideal 1.20x entry multiple
    up to 20. Ties are broken by mint address at the call site.
    """
    buy_share = stats["buy_sol"] / stats["total_sol"] if stats["total_sol"] else 0.0
    score = buy_share * 40.0
    score += min(stats["trades"], 40) / 40.0 * 20.0
    score += min(len(stats["buyers"]), 20) / 20.0 * 20.0
    score += max(0.0, 20.0 - abs(price_ratio - IDEAL_PRICE_RATIO) * 80.0)
    return score


def _entry_orders(state, slots_left):
    """Buy the best qualifying candidates, up to the free position slots."""
    if slots_left <= 0:
        return []
    candidates = []
    for mint in sorted(_stats):
        if mint in _entered or mint in _jumped or mint in state.positions:
            continue
        curve = state.curves.get(mint)
        creation_price = _creation_price.get(mint)
        if curve is None or curve.complete or not creation_price:
            continue
        if curve.created_slot is None or state.slot - curve.created_slot > MAX_AGE_SLOTS:
            continue
        if state.slot - curve.reserves_slot > MAX_STALE_SLOTS:
            continue
        if not MIN_REAL_RESERVE <= curve.real_quote_reserves <= MAX_REAL_RESERVE:
            continue
        price = _curve_price(curve)
        if price <= 0:
            continue
        price_ratio = price / creation_price
        if not MIN_PRICE_RATIO <= price_ratio <= MAX_PRICE_RATIO:
            continue
        stats = _stats[mint]
        if stats["trades"] < MIN_TRADES or len(stats["buyers"]) < MIN_BUYERS:
            continue
        if stats["total_sol"] <= 0:
            continue
        if stats["buy_sol"] / stats["total_sol"] < MIN_BUY_SOL_SHARE:
            continue
        # Stake: our cap, further capped by the harness 1%-of-real-reserve
        # order cap; below the minimum stake the coin is not worth the fees.
        stake = min(MAX_STAKE, state.max_buy_lamports(mint))
        if stake < MIN_STAKE:
            continue
        candidates.append((_candidate_score(stats, price_ratio), mint, stake))
    # Best score first; mint address breaks ties so both runs agree exactly.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    orders = []
    free_cash = state.free_cash_lamports()
    tx_fee = state.tx_fee_lamports()
    for _score, mint, stake in candidates:
        if len(orders) >= slots_left:
            break
        if free_cash < stake + tx_fee:
            continue
        client_id = _next_client_id()
        _order_kinds[client_id] = (mint, "buy")
        _entered.add(mint)
        orders.append({"side": "buy", "client_id": client_id, "mint": mint,
                       "quote_lamports": int(stake),
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free_cash -= stake + tx_fee
    return orders


def on_batch(state, batch):
    _process_fills(batch)
    _process_events(batch)
    orders = _exit_orders(state)
    # Open slots count held positions plus buys still in flight; exits sent
    # this batch do not free a slot until their fills come back.
    committed = state.committed_position_count()
    orders.extend(_entry_orders(state, MAX_OPEN_POSITIONS - committed))
    # Stay well inside the harness per-batch order cap.
    cap = state.hello["caps"]["max_orders_per_batch"]
    return orders[:cap]


if __name__ == "__main__":
    makefun_bot.run(on_batch)
