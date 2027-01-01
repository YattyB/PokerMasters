"""Exploitative 6-max bot: opponent tracking, weighted ranges, Monte Carlo EV of each action."""
import sys
from collections import defaultdict

import numpy as np

from pokerbot import Bot, call, check, fold, raise_to, run
from evalnp import RANKS, SUITS, POP, STRAIGHT, card, evaluate
from preflop_table import PCT

# Tunable parameters (tune.py can override them through the BOT_PARAMS environment variable).
P = dict(
    open_utg=0.16, open_hj=0.21, open_co=0.30, open_btn=0.47, open_sb=0.40,
    open_size=2.5, value3=0.35, bluff3=0.06, call_margin=0.0, real_ip=0.92, real_oop=0.72,
    call_cap=0.40, bet_margin=0.04, raise_margin=0.10, fold_scale=1.0, bet_t=0.62,
    bluff_floor=0.14, call_t=0.45, post_real=0.90, allin_margin=0.02, sims=1.0, r3_margin=0.0,
    st_jam=0.54, st_pre=0.25, st_open=8.0, st_limp=1.0,
)

CARDS = [r + s for r in RANKS for s in SUITS]
BITS = np.array([card(c) for c in CARDS], np.int64)
INDEX = {c: i for i, c in enumerate(CARDS)}
C1, C2 = (np.array(x) for x in zip(*[(i, j) for i in range(52) for j in range(i + 1, 52)]))
COMBO = BITS[C1] | BITS[C2]


def _name(i, j):
    a, b = CARDS[i], CARDS[j]
    if RANKS.index(a[0]) < RANKS.index(b[0]):
        a, b = b, a
    return a[0] + b[0] + ("" if a[0] == b[0] else "s" if a[1] == b[1] else "o")


CPCT = np.array([PCT[_name(i, j)] for i, j in zip(C1, C2)])


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def board_strength(board):
    """For all 1326 combos: percentile of the made hand on this board (1 = best), lifted for draws."""
    bm = 0
    for c in board:
        bm |= card(c)
    h = COMBO | np.int64(bm)
    score = evaluate(h)
    live = (COMBO & bm) == 0
    ref = np.sort(score[live])
    s = (np.searchsorted(ref, score, "left") + np.searchsorted(ref, score, "right")) / (2.0 * len(ref))
    if len(board) < 5:
        suits = [(h >> (13 * k)) & 8191 for k in range(4)]
        flush_draw = np.zeros(len(h), bool)
        for k in range(4):
            mine = ((COMBO >> (13 * k)) & 8191) != 0
            flush_draw |= (POP[suits[k]] == 4) & mine
        ranks = suits[0] | suits[1] | suits[2] | suits[3]
        outs = sum((STRAIGHT[ranks | (1 << r)] != 0).astype(np.int64) for r in range(13))
        outs = np.where(STRAIGHT[ranks] != 0, 0, outs)
        s = np.where(outs >= 2, np.maximum(s, 0.64), s)
        s = np.where(outs == 1, np.maximum(s, 0.48), s)
        s = np.where(flush_draw, np.maximum(s + 0.08, 0.70), s)
    return np.clip(s, 0, 1)


class Stats:
    def __init__(self):
        self.n = defaultdict(float)

    def rate(self, num, den, prior, weight=12.0):
        return (self.n[num] + prior * weight) / (self.n[den] + weight)

    vpip = property(lambda s: s.rate("vpip", "hands", 0.30))
    pfr = property(lambda s: s.rate("pfr", "hands", 0.17))
    threebet = property(lambda s: s.rate("3b", "3b_opp", 0.06))
    f3bet = property(lambda s: s.rate("f3", "f3_opp", 0.50, 6))
    fold_bet = property(lambda s: s.rate("fb", "fb_opp", 0.45, 10))
    agg = property(lambda s: s.rate("agg", "post", 0.30))
    bluff = property(lambda s: s.rate("bluffs", "shown_bets", P["bluff_floor"], 10))


class PokerBot(Bot):
    def __init__(self):
        self.stats = defaultdict(Stats)
        self.rng = np.random.default_rng()
        self.bb, self.me = 100, None
        self.cache = {}

    def on_start(self, info):
        self.bb = info["big_blind"]
        self.me = info["you"]

    # ---------- learning ----------
    def on_hand_end(self, r):
        ids, history = r["players"], r["history"]
        raises, vp, pf, dealt = 0, set(), set(), set(range(len(ids)))
        street, bet_made = "preflop", False
        aggressors = defaultdict(list)
        for a in history:
            s, act, st = a["seat"], a["action"], a["street"]
            n = self.stats[ids[s]].n
            if st != street:
                street, bet_made = st, False
            if st == "preflop":
                if raises == 1 and s not in pf:
                    n["3b_opp"] += 1
                    n["3b"] += act == "raise"
                if raises >= 2 and s in pf:
                    n["f3_opp"] += 1
                    n["f3"] += act == "fold"
                if act in ("call", "raise"):
                    vp.add(s)
                if act == "raise":
                    raises += 1
                    pf.add(s)
            else:
                n["post"] += act in ("bet", "raise", "call", "check", "fold")
                if bet_made and act in ("fold", "call", "raise"):
                    n["fb_opp"] += 1
                    n["fb"] += act == "fold"
                if act in ("raise", "bet"):
                    n["agg"] += 1
                    bet_made = True
                    aggressors[s].append(st)
        for s in dealt:
            n = self.stats[ids[s]].n
            n["hands"] += 1
            n["vpip"] += s in vp
            n["pfr"] += s in pf
        for seat, cards in r.get("shown", {}).items():
            s = int(seat)
            i = INDEX[cards[0]], INDEX[cards[1]]
            k = int(np.flatnonzero(COMBO == (BITS[i[0]] | BITS[i[1]]))[0])
            for st in aggressors.get(s, []):
                nb = {"flop": 3, "turn": 4, "river": 5}[st]
                n = self.stats[ids[s]].n
                n["shown_bets"] += 1
                n["bluffs"] += board_strength(r["board"][:nb])[k] < 0.5

    def is_station(self, pid):
        """Seen enough to know this player calls almost anything."""
        o = self.stats[pid]
        return o.n["hands"] >= 12 and o.n["fb_opp"] >= 4 and o.vpip >= 0.55 and o.fold_bet <= 0.30

    # ---------- ranges ----------
    def ranges(self, s):
        """Weight vector over the 1326 combos for every opponent still in the hand."""
        opps = [i for i in range(len(s.players)) if i != s.seat and not s.folded[i]]
        dead = 0
        for c in s.hole_cards + s.board:
            dead |= card(c)
        live = ((COMBO & dead) == 0).astype(float)
        W = {i: live.copy() for i in opps}
        raises, street, level, bet_level = 0, "preflop", self.bb, 0
        pot, bets = 150, defaultdict(int, {0: 50, 1: self.bb})
        acted = {}
        for a in s.history:
            i, act, st = a["seat"], a["action"], a["street"]
            if st != street:
                street, bets, bet_level = st, defaultdict(int), 0
            amt = a.get("amount", 0)
            added = amt - bets[i] if act in ("raise", "bet") else amt if act == "call" else 0
            if i in W:
                o = self.stats[s.players[i]]
                if st == "preflop":
                    if act in ("raise", "bet"):
                        t = o.pfr if raises == 0 else o.threebet if raises == 1 else min(0.04, o.threebet)
                        if amt >= 40 * self.bb:  # shoves: maniacs do it wider
                            t = max(0.035, min(t, 0.08) if o.pfr < 0.35 else o.pfr * 0.6)
                        acted[i] = (sig((max(t, 0.025) - CPCT) / 0.025) + 0.01, True)
                    elif act == "call":
                        hi = min(0.95, o.vpip * 1.1 + 0.05) if raises <= 1 else min(0.2, o.vpip * 0.6)
                        lo = min(o.threebet if raises else o.pfr * 0.6, hi * 0.5)
                        acted[i] = (sig((hi - CPCT) / 0.04) * (0.25 + 0.75 * sig((CPCT - lo) / 0.03)) + 0.01, False)
                else:
                    nb = {"flop": 3, "turn": 4, "river": 5}[st]
                    st_ = self.strength(s.board[:nb])
                    frac = added / max(pot, 1)
                    if act in ("raise", "bet"):
                        t = P["bet_t"] - 0.6 * (o.agg - 0.30) + 0.08 * min(frac, 1.5) + (0.12 if bet_level else 0)
                        b = min(0.6, o.bluff * (0.5 + o.agg / 0.6))
                        W[i] *= b + (1 - b) * sig((st_ - min(t, 0.93)) / 0.07)
                    elif act == "call":
                        t = P["call_t"] + 0.15 * min(frac, 1.5) - 0.5 * (0.45 - o.fold_bet)
                        W[i] *= 0.08 + 0.92 * sig((st_ - t) / 0.09)
                    elif act == "check":
                        W[i] *= 1 - 0.35 * sig((st_ - 0.85) / 0.05)
            if act in ("raise", "bet"):
                if st == "preflop":
                    raises += 1
                bet_level += 1
                bets[i] = amt
            elif act == "call":
                bets[i] += amt
            pot += max(added, 0)
        for i in W:
            if i in acted:
                W[i] *= acted[i][0]
            if W[i].sum() <= 0:
                W[i] = live.copy()
        return W

    def strength(self, board):
        key = "".join(board)
        if key not in self.cache:
            if len(self.cache) > 50:
                self.cache.clear()
            self.cache[key] = board_strength(board)
        return self.cache[key]

    def sample(self, s, W, M):
        """Sample opponent hands and runouts. Returns my score, opp scores (K x M), opp combo ids."""
        dead = 0
        mine = 0
        for c in s.hole_cards:
            mine |= card(c)
        bm = 0
        for c in s.board:
            bm |= card(c)
        dead = mine | bm
        used = np.full(M, dead, np.int64)
        ok = np.ones(M, bool)
        ids = []
        for w in W.values():
            cdf = np.cumsum(w)
            k = np.searchsorted(cdf, self.rng.random(M) * cdf[-1], "right").clip(0, 1325)
            ok &= (used & COMBO[k]) == 0
            used |= COMBO[k]
            ids.append(k)
        used = used[ok]
        ids = [k[ok] for k in ids]
        m = len(used)
        board = np.full(m, bm, np.int64)
        need = 5 - len(s.board)
        if need:
            r = self.rng.random((m, 52))
            r[(used[:, None] & BITS[None, :]) != 0] = 2.0
            d = np.argpartition(r, need, axis=1)[:, :need]
            board |= np.bitwise_or.reduce(BITS[d], axis=1)
        me = evaluate(board | mine)
        opp = np.stack([evaluate(board | COMBO[k]) for k in ids])
        return me, opp, ids

    @staticmethod
    def share(me, opp, mask):
        """My share of the pot per sample against the opponents selected by mask."""
        o = np.where(mask, opp, -1)
        best = o.max(axis=0)
        ties = (o == me).sum(axis=0)
        return np.where(me > best, 1.0, np.where(me == best, 1.0 / (1 + ties), 0.0))

    # ---------- decisions ----------
    def act(self, s):
        if not any(not s.folded[i] for i in range(len(s.players)) if i != s.seat):
            return check() if s.can_check else call()
        return self.preflop(s) if s.street == "preflop" else self.postflop(s)

    def in_position(self, s):
        order = lambda i: i  # postflop order is seat order: higher seat acts later
        return all(order(s.seat) > order(i) for i in range(len(s.players)) if i != s.seat and not s.folded[i])

    def preflop(self, s):
        bb = self.bb
        k = INDEX[s.hole_cards[0]], INDEX[s.hole_cards[1]]
        pct = PCT[_name(*k)]
        suited = s.hole_cards[0][1] == s.hole_cards[1][1]
        raises = [a for a in s.history if a["action"] in ("raise", "bet")]
        limpers = sum(a["action"] == "call" for a in s.history) if not raises else 0
        seat = s.seat
        behind = [i for i in ([0, 1] if seat >= 2 else [1] if seat == 0 else []) + list(range(seat + 1, 6) if seat >= 2 else [])
                  if not s.folded[i]]
        if not raises:
            vp = np.mean([self.stats[s.players[i]].vpip for i in behind]) if behind else 0.3
            width = float(np.clip(1.0 + (0.30 - vp) * 1.0, 0.8, 1.35))
            rng_ = {2: P["open_utg"], 3: P["open_hj"], 4: P["open_co"], 5: P["open_btn"], 0: P["open_sb"], 1: 0.22}[seat] * width
            if limpers:
                rng_ *= 0.75
            stations = any(self.is_station(s.players[i]) for i in range(6) if i != seat and not s.folded[i])
            if s.can_raise and stations and pct < P["st_pre"]:
                return s.clamp_raise((P["st_open"] + limpers) * bb)
            if stations and 0 < s.to_call <= bb and pct < P["st_limp"]:
                return call()
            if s.can_raise and pct < rng_ and not (stations and P["st_limp"] and pct >= P["st_pre"]):
                size = P["open_size"] * bb + limpers * bb
                if vp > 0.45 and pct < 0.12:  # loose callers: charge them
                    size = (4.5 + limpers) * bb
                return s.clamp_raise(size)
            if s.can_check:
                return check()
            if (limpers or seat == 0) and s.to_call <= bb and (pct < 0.45 or suited and pct < 0.65):
                return call()
            return fold()

        # facing a raise
        last = raises[-1]
        opener = self.stats[s.players[last["seat"]]]
        level = len(raises)
        big = s.to_call >= 15 * bb
        W = self.ranges(s)
        me, opp, _ = self.sample(s, W, 2500 if s.time_bank_ms > 2000 else 500)
        eq = float(self.share(me, opp, True).mean())
        odds = s.to_call / (s.pot + s.to_call)
        ip = self.in_position(s)

        if level == 1 and not big:
            value = float(np.clip(opener.pfr * P["value3"], 0.028, 0.11))
            if s.can_raise and pct < value:
                return s.clamp_raise(last["amount"] * (3.0 if ip else 4.0) + s.pot * 0.25)
            bluffable = suited and (s.hole_cards[0][0] == "A" or s.hole_cards[1][0] == "A") and pct > 0.12
            if s.can_raise and bluffable and opener.f3bet > 0.55 and self.rng.random() < P["bluff3"] * 6:
                return s.clamp_raise(last["amount"] * (3.0 if ip else 4.0))
        elif s.can_raise and (pct < 0.012 or pct < 0.028 and eq > 0.48):
            return s.clamp_raise(s.max_raise if level >= 2 or big else last["amount"] * 2.5)

        if s.stacks[s.seat] <= s.to_call:  # calling is all-in: pure equity
            return call() if eq > odds + P["allin_margin"] else fold()
        real = 1.0 if big else (P["real_ip"] if ip else P["real_oop"])
        if not big and (suited or s.hole_cards[0][0] == s.hole_cards[1][0]):
            real += 0.08
        cap = P["call_cap"] if level == 1 else 0.12
        if seat == 1 and level == 1:
            cap = min(0.75, cap * 1.6)
        if eq * real > odds + P["call_margin"] and (pct < cap or big and eq > odds + 0.08):
            return call()
        return check() if s.can_check else fold()

    def postflop(self, s):
        W = self.ranges(s)
        bank = s.time_bank_ms
        M = int(((6000 if len(W) <= 2 else 4000) if bank > 3000 else 1200 if bank > 800 else 300) * P["sims"])
        me, opp, ids = self.sample(s, W, M)
        if len(me) < 50:
            return check() if s.can_check else fold()
        K, m = opp.shape
        st = self.strength(s.board)
        eq = float(self.share(me, opp, True).mean())
        pot, to_call = s.pot, min(s.to_call, s.my_stack)
        river, ip = s.street == "river", self.in_position(s)
        real = 1.0 if river else P["post_real"] + (0.07 if ip else -0.05)
        if s.my_stack <= to_call:
            real = 1.0
        if to_call:
            base, best = eq * real * (pot + to_call) - to_call, call()
            if base <= 0:
                base, best = 0.0, fold()
        else:
            base, best = eq * real * pot, check()
        if not s.can_raise:
            return best

        stations = [j for j, i in enumerate(W) if s.stacks[i] and self.is_station(s.players[i])]
        if stations:
            # jam when far ahead of what the callers hold
            mask = np.zeros((K, m), bool)
            mask[stations] = True
            need = P["st_jam"] + (0.05 if len(stations) < K else 0.0)
            if float(self.share(me, opp, mask).mean()) >= need and eq >= 0.45:
                return raise_to(s.max_raise)

        margin = (P["raise_margin"] if to_call else P["bet_margin"]) * pot
        u = self.rng.random((K, m))
        top = max(s.bets)
        pot_after_call = pot + to_call
        targets = [top + f * pot_after_call for f in (0.33, 0.6, 0.9, 1.4)]
        if s.max_raise - top <= 2.5 * pot_after_call or eq > 0.85:
            targets.append(s.max_raise)
        best_ev = base + margin
        seen = set()
        opp_seats = list(W)
        for target in targets:
            target = int(max(s.min_raise, min(s.max_raise, target)))
            if target in seen:
                continue
            seen.add(target)
            cost = target - s.my_bet
            frac = (target - top) / max(pot_after_call, 1)
            cont = np.zeros((K, m), bool)
            for j, (i, w) in enumerate(W.items()):
                o = self.stats[s.players[i]]
                f = o.fold_bet * (0.62 + 0.55 * min(frac, 2.0)) * P["fold_scale"]
                if to_call:
                    f *= 0.75  # someone who already bet folds less often
                f = float(np.clip(f, 0.03, 0.88))
                order = np.argsort(st)
                cw = np.cumsum(w[order])
                thr = st[order][min(np.searchsorted(cw, f * cw[-1]), 1325)]
                cont[j] = u[j] < sig((st[ids[j]] - thr) / 0.06)
                if s.stacks[i] == 0:
                    cont[j] = True
            n = cont.sum(axis=0)
            called = n > 0
            sh = self.share(me, opp, cont)
            opp_add = target - np.array([s.bets[i] for i in opp_seats])
            opp_add = np.minimum(opp_add, [s.stacks[i] for i in opp_seats])
            final = pot + cost + (cont * opp_add[:, None]).sum(axis=0)
            r = 1.0 if river or target == s.max_raise else real
            ev = float(np.where(called, sh * r * final - cost, pot).mean())
            if called.any():
                eq_called = float(sh[called].mean())
                if not river and target < s.max_raise:
                    # being raised hurts medium hands
                    aggr = np.mean([self.stats[s.players[i]].agg for i in opp_seats])
                    ev -= aggr * 0.25 * cost * max(0.0, 0.8 - eq_called) * float(called.mean())
                if target == s.max_raise and cost > 2 * pot and eq_called < 0.5:
                    continue
            if ev > best_ev:
                best_ev, best = ev, raise_to(target)
        return best


if __name__ == "__main__":
    import json, os
    P.update(json.loads(os.environ.get("BOT_PARAMS", "{}")))
    run(PokerBot())
