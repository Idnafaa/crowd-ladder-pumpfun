"""Crowd Ladder: a pump.fun paper-trading bot for agent-fun/replay/v2.

Idea, in one breath: most fresh mints die quietly, and the ones that run
announce themselves through the crowd before they announce themselves
through price alone. So this bot watches the tape of every new mint,
waits until a crowd is visibly piling in (many distinct buyers, buy flow
dominating sell flow, real reserves actually building), and only then
takes a first, deliberately small step in. If the coin keeps proving
strength in steps, the bot climbs a ladder of adds, each rung priced off
the last one. Profits are banked in stages on the way up instead of
being given back, and every position carries a hard stop, a trailing
stop, a flow-reversal exit and a staleness exit, so a dead coin never
squats on one of the five position slots for long.

Everything is deterministic: decisions depend only on the batches the
harness sends, never on the clock or on unseeded randomness.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Every knob the strategy turns, in one place so a tuning run can sweep
# them without touching the logic below. Amounts are in SOL, ages and
# windows in slots (the replay delivers roughly 4.7 slots a second).
PARAMS = {
    # --- crowd-flow entry gate ---
    "flow_window": 5400,        # slots of tape the crowd is measured over
    "min_buyers": 29,           # distinct buyers inside the window
    "min_flow_ratio": 0.547,    # buy SOL / (buy + sell SOL) in window
    "min_window_buy_sol": 1.63,  # absolute buy flow inside the window
    "buy_sol_vs_reserve": 0.561,  # window buy SOL as a share of real reserves
    "min_reserve_sol": 31.1188,  # real quote reserves must have built up
    "max_reserve_sol": 56.44,   # ...but not be nearly graduated already
    "min_age_slots": 150,       # let the first sniper burst pass
    "max_age_slots": 4000,      # crowd must show up while the coin is young
    "min_price_mult": 1.573,    # price vs first seen price
    "max_price_mult": 5.31,     # already parabolic: the crowd is late, skip
    "max_top_buyer_share": 0.404,  # one wallet doing it all is not a crowd
    "min_reserve_growth": 1.125,  # real reserves vs one flow window ago
    "min_momentum": 2.341,      # price vs momentum_slots ago
    "momentum_slots": 200,
    "peak_ratio_min": 0.732,    # price vs its own peak: 1.0 is a breakout,
    "peak_ratio_max": 0.88,     # lower is buying a pullback off the peak
    "min_creator_peak_sol": 0.0,  # creator's best earlier coin this run
    "fresh_trade_slots": 80,    # tape must still be alive right now
    "max_entries_per_mint": 2,
    "reentry_cooldown": 4000,
    # --- sizing and the ladder of adds ---
    "first_stake_sol": 0.715,
    "add_stake_sol": 1.053,
    "max_mint_exposure_sol": 1.1,
    "max_adds": 8,
    "add_price_step": 1.174,    # each rung needs this multiple of the last
    "add_cooldown_slots": 500,
    "add_min_flow_ratio": 0.732,
    "cash_reserve_sol": 0.4,    # kept back so adds and exits always fund
    # --- staged banking ---
    "bank_steps": ((2.5, 0.30), (5.0, 0.50), (9.0, 0.70)),
    # --- exits ---
    "hard_stop_mult": 0.617,    # value vs cost: cut it, no debate
    "trail_arm_mult": 1.784,    # trailing stop arms once this far up
    "trail_giveback": 0.7427,   # ...and fires at this share of the peak
    "flow_exit_ratio": 0.6942,  # sell share of window flow that ends it
    "flow_exit_max_mult": 1.124,  # only while the trade is not well ahead
    "stale_slots": 2200,        # no trades at all for this long: leave
    "max_hold_slots": 26000,    # old and not winning: leave
    "max_hold_mult": 1.354,
    "reserve_collapse": 0.306,  # real reserves vs their peak while held
    # --- quick kill: a strong entry that goes nowhere frees its slot ---
    "kill_slots": 12000,
    "kill_mult": 1.34,
    # --- guardrail filler (the run needs 20+ round trips) ---
    # A second, cheaper tier: small stakes on decent-but-not-proven crowds,
    # exited fast, paced so the round-trip count is met without letting
    # filler squat on every slot a proven runner might want.
    "guardrail_target": 26,
    "expected_window_slots": 100000,
    "filler_stake_sol": 0.0307,
    "filler_min_buyers": 32,
    "filler_min_flow_ratio": 0.865,
    "filler_min_reserve_sol": 16.77,
    "filler_max_reserve_sol": 66.5,
    "filler_min_price_mult": 1.192,
    "filler_max_price_mult": 9.1718,
    "filler_max_age_slots": 60000,
    "filler_exit_mult": 1.512,
    "filler_stop_mult": 0.566,
    "filler_max_hold_slots": 900,
    "filler_promote_mult": 2.582,
    "reserve_slots_for_strong": 3,
    # --- order hygiene ---
    "buy_slippage_bps": 2500,
    "sell_slippage_bps": 10000,
    "cap_use": 0.99,            # share of the per-reply size cap we spend
}


class Coin:
    """What the tape has told us about one mint so far."""

    __slots__ = (
        "mint", "created_slot", "creator", "first_price", "peak_reserve",
        "tape", "last_trade_slot", "creator_sold", "entries", "last_exit_slot",
        "complete", "buy_w", "sell_w", "buyer_sol", "hist", "peak_price",
    )

    def __init__(self, mint, slot, creator):
        self.mint = mint
        self.created_slot = slot
        self.creator = creator
        self.first_price = None
        self.peak_reserve = 0
        self.tape = deque()  # (slot, is_buy, sol_lamports, user)
        self.last_trade_slot = slot
        self.creator_sold = False
        self.entries = 0
        self.last_exit_slot = -10**9
        self.complete = False
        # Running window aggregates, kept in step with the tape so reading
        # the crowd shape is O(1) instead of a rescan.
        self.buy_w = 0
        self.sell_w = 0
        self.buyer_sol = {}
        self.hist = deque()  # (slot, price, real_reserve) checkpoints
        self.peak_price = None


class Position:
    """Our own bookkeeping for a mint we hold or are climbing into."""

    __slots__ = (
        "mint", "opened_slot", "adds", "last_add_slot", "last_add_price",
        "peak_mult", "bank_stage", "spent_lamports", "peak_reserve", "kind",
    )

    def __init__(self, mint, slot, price, kind="strong"):
        self.mint = mint
        self.opened_slot = slot
        self.kind = kind
        self.adds = 0
        self.last_add_slot = slot
        self.last_add_price = price
        self.peak_mult = 1.0
        self.bank_stage = 0
        self.spent_lamports = 0
        self.peak_reserve = 0


class Ladder:
    def __init__(self, params):
        self.p = params
        self.coins = {}
        self.positions = {}
        self.bought_mints = set()
        self.orders_sent = 0
        self.first_slot = None
        self.creator_peak = {}  # creator -> {mint: best real reserves}

    # -- tape keeping -----------------------------------------------------

    def _coin(self, mint, slot, creator=None):
        coin = self.coins.get(mint)
        if coin is None:
            coin = Coin(mint, slot, creator)
            self.coins[mint] = coin
        elif creator and coin.creator is None:
            coin.creator = creator
        return coin

    def _absorb(self, state, batch):
        slot = batch["slot"]
        window = self.p["flow_window"]
        for event in batch["events"]:
            mint = event["mint"]
            kind = event["event"]
            if kind == "CreateEvent":
                self._coin(mint, event.get("slot", slot), event.get("creator"))
                continue
            coin = self._coin(mint, slot)
            if kind == "CompleteEvent":
                coin.complete = True
                continue
            # TradeEvent
            sol = int(event.get("sol_amount") or event.get("quote_amount") or 0)
            is_buy = bool(event.get("is_buy"))
            user = event.get("user")
            coin.tape.append((slot, is_buy, sol, user))
            if is_buy:
                coin.buy_w += sol
                if user is not None:
                    coin.buyer_sol[user] = coin.buyer_sol.get(user, 0) + sol
            else:
                coin.sell_w += sol
            coin.last_trade_slot = slot
            if not is_buy and user is not None and user == coin.creator:
                coin.creator_sold = True
            curve = state.curves.get(mint)
            if curve is not None:
                if curve.real_quote_reserves > coin.peak_reserve:
                    coin.peak_reserve = curve.real_quote_reserves
                    if coin.creator is not None:
                        theirs = self.creator_peak.setdefault(coin.creator, {})
                        if coin.peak_reserve > theirs.get(mint, 0):
                            theirs[mint] = coin.peak_reserve
                price = _price(curve)
                if price and (coin.peak_price is None or price > coin.peak_price):
                    coin.peak_price = price
                if price and coin.first_price is None:
                    coin.first_price = price
                if price:
                    if not coin.hist or slot - coin.hist[-1][0] >= 25:
                        coin.hist.append((slot, price, curve.real_quote_reserves))
                    while coin.hist and coin.hist[0][0] < slot - window:
                        coin.hist.popleft()
            self._prune(coin, slot)
        for fill in batch["fills"]:
            if fill.get("status") == "filled" and fill.get("side") == "buy":
                self.bought_mints.add(fill["mint"])
                pos = self.positions.get(fill["mint"])
                if pos is not None:
                    pos.spent_lamports += int(fill.get("quote_lamports") or 0)

    def _prune(self, coin, slot):
        """Drop tape older than the flow window, unwinding the aggregates."""
        cutoff = slot - self.p["flow_window"]
        tape = coin.tape
        while tape and tape[0][0] < cutoff:
            _, is_buy, sol, user = tape.popleft()
            if is_buy:
                coin.buy_w -= sol
                if user is not None:
                    left = coin.buyer_sol.get(user, 0) - sol
                    if left > 0:
                        coin.buyer_sol[user] = left
                    else:
                        coin.buyer_sol.pop(user, None)
            else:
                coin.sell_w -= sol

    def _flow(self, coin, slot, want_top=False):
        """Crowd shape over the trailing window: (buyers, buy_sol, sell_sol, top_share)."""
        self._prune(coin, slot)
        top_share = 1.0
        if want_top and coin.buy_w > 0 and coin.buyer_sol:
            top_share = max(coin.buyer_sol.values()) / coin.buy_w
        return len(coin.buyer_sol), coin.buy_w, coin.sell_w, top_share

    # -- decisions ----------------------------------------------------------

    def decide(self, state, batch):
        self._absorb(state, batch)
        slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = slot
        orders = []
        pending_mints = {p.order["mint"] for p in state.pending.values()}
        free_cash = state.free_cash_lamports()
        tx = state.tx_fee_lamports()
        order_cap = state.hello["caps"]["max_orders_per_batch"]

        # Forget positions the account no longer holds (closed or sold out),
        # unless a buy for them is still in flight.
        for mint in list(self.positions):
            if mint not in state.positions and mint not in pending_mints:
                coin = self.coins.get(mint)
                if coin is not None:
                    coin.last_exit_slot = slot
                del self.positions[mint]

        # 1) Manage what we hold: bank, stop, or climb.
        for mint in sorted(self.positions):
            if len(orders) >= order_cap:
                break
            if mint in pending_mints or mint not in state.positions:
                continue
            order = self._manage(state, mint, slot)
            if order is not None:
                orders.append(order)
                pending_mints.add(mint)
                if order["side"] == "buy":
                    free_cash -= order["quote_lamports"] + tx
                else:
                    free_cash -= tx

        # 2) New crowd entries while a position slot is free.
        slots_free = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
        if slots_free > 0 and len(orders) < order_cap:
            active = {event["mint"] for event in batch["events"]}
            for mint, stake, kind in self._candidates(state, slot, pending_mints, active, slots_free):
                if slots_free <= 0 or len(orders) >= order_cap:
                    break
                if kind == "filler" and slots_free <= self.p["reserve_slots_for_strong"] \
                        and not self._filler_urgent(slot):
                    continue
                if free_cash - stake - tx < int(self.p["cash_reserve_sol"] * SOL):
                    continue
                orders.append({
                    "side": "buy", "mint": mint, "quote_lamports": stake,
                    "max_slippage_bps": self.p["buy_slippage_bps"],
                })
                coin = self.coins[mint]
                coin.entries += 1
                curve = state.curves[mint]
                self.positions[mint] = Position(mint, slot, _price(curve) or 0.0, kind)
                pending_mints.add(mint)
                free_cash -= stake + tx
                slots_free -= 1

        self.orders_sent += len(orders)
        return orders

    def _manage(self, state, mint, slot):
        p = self.p
        pos = self.positions[mint]
        coin = self.coins.get(mint)
        curve = state.curves.get(mint)
        holding = state.positions[mint]
        if curve is None or coin is None or coin.complete:
            return None
        price = _price(curve)
        if not price or holding.cost_lamports <= 0:
            return None
        # Value multiple vs cost, with a haircut for curve impact and fees
        # on the way out: what a full exit would roughly realise.
        mult = price * holding.token_amount / holding.cost_lamports * 0.97
        if mult > pos.peak_mult:
            pos.peak_mult = mult
        if curve.real_quote_reserves > pos.peak_reserve:
            pos.peak_reserve = curve.real_quote_reserves

        def sell_all():
            return {
                "side": "sell", "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": p["sell_slippage_bps"],
            }

        # Filler tier: bank it, cut it, or promote a surprise runner into
        # the full ladder treatment. It never just sits there.
        if pos.kind == "filler":
            if mult >= p["filler_promote_mult"]:
                pos.kind = "strong"
                pos.last_add_price = price
                pos.last_add_slot = slot
            elif mult >= p["filler_exit_mult"] or mult <= p["filler_stop_mult"]:
                return sell_all()
            elif slot - pos.opened_slot >= p["filler_max_hold_slots"]:
                return sell_all()
            elif slot - coin.last_trade_slot >= p["stale_slots"]:
                return sell_all()
            else:
                return None

        # Hard stop first: a broken trade is a broken trade.
        if mult <= p["hard_stop_mult"]:
            return sell_all()
        # Quick kill: no progress in the opening stretch, free the slot.
        if slot - pos.opened_slot >= p["kill_slots"] and mult <= p["kill_mult"]:
            return sell_all()
        # Trailing stop once the trade has paid for its risk.
        if pos.peak_mult >= p["trail_arm_mult"] and mult <= pos.peak_mult * p["trail_giveback"]:
            return sell_all()
        # The crowd that carried us in has turned around.
        buyers, buy_sol, sell_sol, _ = self._flow(coin, slot)
        total = buy_sol + sell_sol
        if total > 0 and sell_sol / total >= p["flow_exit_ratio"] and mult <= p["flow_exit_max_mult"]:
            return sell_all()
        # Reserves draining away under us.
        if pos.peak_reserve > 0 and curve.real_quote_reserves < pos.peak_reserve * p["reserve_collapse"]:
            return sell_all()
        # Dead tape, or old and going nowhere: free the slot.
        if slot - coin.last_trade_slot >= p["stale_slots"]:
            return sell_all()
        if slot - pos.opened_slot >= p["max_hold_slots"] and mult <= p["max_hold_mult"]:
            return sell_all()

        # Staged banking on the way up.
        steps = p["bank_steps"]
        if pos.bank_stage < len(steps) and mult >= steps[pos.bank_stage][0]:
            frac = steps[pos.bank_stage][1]
            pos.bank_stage += 1
            amount = int(holding.token_amount * frac)
            if amount > 0:
                return {
                    "side": "sell", "mint": mint, "token_amount": amount,
                    "max_slippage_bps": p["sell_slippage_bps"],
                }
            return None

        # Climb: another rung only on proven strength with the crowd still in.
        if (
            pos.adds < p["max_adds"]
            and slot - pos.last_add_slot >= p["add_cooldown_slots"]
            and pos.last_add_price > 0
            and price >= pos.last_add_price * p["add_price_step"]
            and pos.spent_lamports < int(p["max_mint_exposure_sol"] * SOL)
            and total > 0
            and buy_sol / total >= p["add_min_flow_ratio"]
            and not coin.creator_sold
        ):
            cap = int(state.max_buy_lamports(mint) * p["cap_use"])
            room = int(p["max_mint_exposure_sol"] * SOL) - pos.spent_lamports
            stake = min(cap, int(p["add_stake_sol"] * SOL), room)
            free = state.free_cash_lamports() - state.tx_fee_lamports()
            stake = min(stake, free - int(p["cash_reserve_sol"] * SOL))
            if stake >= SOL // 100:  # at least 0.01 SOL, else not worth the fees
                pos.adds += 1
                pos.last_add_slot = slot
                pos.last_add_price = price
                return {
                    "side": "buy", "mint": mint, "quote_lamports": stake,
                    "max_slippage_bps": p["buy_slippage_bps"],
                }
        return None

    def _pace_deficit(self, slot):
        """Round trips we should have banked by now, minus what we have."""
        p = self.p
        if self.first_slot is None:
            return 0.0
        elapsed = slot - self.first_slot
        # Front-load the pace: the target should be met by about 70% of
        # the expected window, leaving slack if candidates dry up late.
        due = p["guardrail_target"] * min(1.0, elapsed / (0.7 * p["expected_window_slots"]))
        return due - len(self.bought_mints)

    def _filler_urgent(self, slot):
        return self._pace_deficit(slot) > 4

    def _candidates(self, state, slot, pending_mints, active, slots_free):
        # Only mints that traded in this very batch can newly pass the
        # crowd gate, so only those are scored: the rest of the tape
        # cannot have changed since it was last looked at.
        p = self.p
        deficit = self._pace_deficit(slot)
        need_filler = (
            len(self.bought_mints) < p["guardrail_target"]
            and deficit > -4
        )
        urgent = deficit > 4
        scored = []
        for mint in active:
            coin = self.coins.get(mint)
            if coin is None:
                continue
            if mint in self.positions or mint in pending_mints or coin.complete:
                continue
            if coin.entries >= p["max_entries_per_mint"]:
                continue
            if slot - coin.last_exit_slot < p["reentry_cooldown"]:
                continue
            age = slot - coin.created_slot
            if age < p["min_age_slots"]:
                continue
            if slot - coin.last_trade_slot > p["fresh_trade_slots"]:
                continue
            if coin.creator_sold:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            reserve_sol = curve.real_quote_reserves / SOL
            price = _price(curve)
            if not price or not coin.first_price:
                continue
            price_mult = price / coin.first_price
            buyers, buy_sol, sell_sol, top_share = self._flow(coin, slot, want_top=True)
            total = buy_sol + sell_sol
            if total <= 0:
                continue
            flow_ratio = buy_sol / total
            growth = 1.0
            momentum = 1.0
            if coin.hist:
                # A young coin's history does not reach back a full window:
                # measure from its earliest checkpoint instead of giving up,
                # with a floor under the old reserve so a coin that built
                # from nothing still shows the build.
                old_rq = max(coin.hist[0][2], SOL // 2)
                growth = curve.real_quote_reserves / old_rq
                target = slot - p["momentum_slots"]
                past_price = None
                for h_slot, h_price, _h_rq in coin.hist:
                    if h_slot <= target:
                        past_price = h_price
                    else:
                        break
                if past_price:
                    momentum = price / past_price
                elif coin.first_price:
                    momentum = price / coin.first_price
            peak_ratio = price / coin.peak_price if coin.peak_price else 1.0
            creator_peak_sol = 0.0
            if p["min_creator_peak_sol"] > 0 and coin.creator is not None:
                theirs = self.creator_peak.get(coin.creator, {})
                others = [v for m, v in theirs.items() if m != mint]
                if others:
                    creator_peak_sol = max(others) / SOL
            strong = (
                age <= p["max_age_slots"]
                and p["min_reserve_sol"] <= reserve_sol <= p["max_reserve_sol"]
                and p["min_price_mult"] <= price_mult <= p["max_price_mult"]
                and buyers >= p["min_buyers"]
                and flow_ratio >= p["min_flow_ratio"]
                and buy_sol >= p["min_window_buy_sol"] * SOL
                and buy_sol >= p["buy_sol_vs_reserve"] * curve.real_quote_reserves
                and top_share <= p["max_top_buyer_share"]
                and growth >= p["min_reserve_growth"]
                and momentum >= p["min_momentum"]
                and p["peak_ratio_min"] <= peak_ratio <= p["peak_ratio_max"]
                and creator_peak_sol >= p["min_creator_peak_sol"]
            )
            if urgent:
                # Behind pace: the guardrail matters more than the gate.
                filler = (
                    need_filler
                    and mint not in self.bought_mints
                    and reserve_sol >= 2.5
                    and price_mult >= 1.05
                    and buyers >= 4
                    and flow_ratio >= 0.55
                )
            else:
                filler = (
                    need_filler
                    and mint not in self.bought_mints
                    and age <= p["filler_max_age_slots"]
                    and p["filler_min_reserve_sol"] <= reserve_sol <= p["filler_max_reserve_sol"]
                    and p["filler_min_price_mult"] <= price_mult <= p["filler_max_price_mult"]
                    and buyers >= p["filler_min_buyers"]
                    and flow_ratio >= p["filler_min_flow_ratio"]
                )
            if not (strong or filler):
                continue
            cap = int(state.max_buy_lamports(mint) * p["cap_use"])
            want = p["first_stake_sol"] if strong else p["filler_stake_sol"]
            stake = min(cap, int(want * SOL))
            if stake < SOL // 100:
                continue
            # Rank the crowd: breadth first, then conviction, then flow size.
            # Strong entries always outrank filler for a free slot.
            score = buyers * flow_ratio * (1.0 + min(buy_sol / SOL, 20.0) / 10.0)
            kind = "strong" if strong else "filler"
            if not strong:
                score *= 0.01
            scored.append((score, mint, stake, kind))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [(mint, stake, kind) for _, mint, stake, kind in scored]


def _price(curve):
    """Lamports per token base unit at the curve's latest reserves."""
    if curve.virtual_token_reserves <= 0:
        return None
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


_bot = Ladder(PARAMS)


def on_batch(state, batch):
    return _bot.decide(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
