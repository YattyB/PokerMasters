"""Range-aware 6-max NLHE bot: opponent modelling + Monte Carlo equity + pot odds.

Uses only the Python standard library plus local modules. Debug to stderr only.
"""
import random
import sys

from pokerbot import Bot, State, all_in, call, check, fold, run
from equity import DECK, RANKS, best7
from preflop import PREFLOP_EQ

_RV = {r: i for i, r in enumerate(RANKS)}


def _hand_key(c1, c2):
    r1, r2 = sorted((_RV[c1[0]], _RV[c2[0]]), reverse=True)
    if r1 == r2:
        return RANKS[r1] + RANKS[r2]
    return RANKS[r1] + RANKS[r2] + ('s' if c1[1] == c2[1] else 'o')


def _build_combos():
    combos = []
    for i, c1 in enumerate(DECK):
        for c2 in DECK[i + 1:]:
            key = _hand_key(c1, c2)
            combos.append((c1, c2, key))
    eq1 = [PREFLOP_EQ[k][0] for _, _, k in combos]
    order = sorted(range(len(combos)), key=lambda j: eq1[j])
    rank = [0.0] * len(combos)
    i = 0
    while i < len(order):
        j = i
        v = eq1[order[i]]
        while j < len(order) and eq1[order[j]] == v:
            j += 1
        avg = (i + j - 1) / 2.0 / (len(order) - 1)
        for k in range(i, j):
            rank[order[k]] = avg
        i = j
    return combos, rank, order


COMBOS, COMBO_RANK, COMBOS_BY_RANK = _build_combos()


def _strength_fits(strength, min_cat, min_rank=0):
    return strength[0] > min_cat or (strength[0] == min_cat and len(strength) > 1 and strength[1] >= min_rank)


def _has_draw(cards, board):
    if len(board) < 3:
        return False
    allc = list(cards) + list(board)
    suits = {}
    for c in allc:
        suits[c[1]] = suits.get(c[1], 0) + 1
    if max(suits.values()) >= 4:
        return True
    rs = sorted({_RV[c[0]] for c in allc}, reverse=True)
    seen = 1
    for i in range(1, len(rs)):
        if rs[i] == rs[i - 1] - 1:
            seen += 1
            if seen >= 4:
                return True
        else:
            seen = 1
    if {12, 0, 1, 2} <= set(rs) or {0, 1, 2, 3} <= set(rs):
        return True
    return False


class MyBot(Bot):
    def __init__(self):
        self.stats = {}
        self.seat_to_pid = {}
        self.bb = 100
        self.sb = 50
        self.n = 6
        self.rng = random.Random()

    def on_start(self, info):
        self.bb = info["big_blind"]
        self.sb = info["small_blind"]
        self.n = info["players"]
        self.stats = {}
        self.seat_to_pid = {}

    def _stat(self, seat):
        pid = self.seat_to_pid.get(seat, str(seat))
        return self.stats.setdefault(pid, {
            "hands": 0, "vpip": 0, "pfr": 0, "post_aggr": 0, "post_chances": 0,
            "calls": 0, "folds": 0, "faced": 0, "shown": 0, "shown_rank": 0.0,
        })

    def on_hand_start(self, hand):
        players = hand.get("players", [])
        if len(players) == self.n:
            self.seat_to_pid = {i: players[i] for i in range(self.n)}
        for seat in range(self.n):
            self._stat(seat)["hands"] += 1

    def on_hand_end(self, result):
        players = result.get("players", [])
        if len(players) == self.n:
            self.seat_to_pid = {i: players[i] for i in range(self.n)}
        hist = result.get("history", [])
        shown = result.get("shown", {})
        pre_seen = set()
        for h in hist:
            seat = h.get("seat")
            if seat is None or seat >= self.n:
                continue
            d = self._stat(seat)
            a = h.get("action")
            st = h.get("street")
            if st == "preflop":
                if a in ("call", "raise", "allin") and seat not in pre_seen:
                    d["vpip"] += 1
                    pre_seen.add(seat)
                if a == "raise":
                    d["pfr"] += 1
            else:
                d["post_chances"] += 1
                if a == "raise":
                    d["post_aggr"] += 1
                elif a == "call":
                    d["calls"] += 1
                elif a == "fold":
                    d["folds"] += 1
        for seat_s, cards in shown.items():
            try:
                seat = int(seat_s)
            except (ValueError, TypeError):
                continue
            if 0 <= seat < self.n and len(cards) == 2:
                d = self._stat(seat)
                d["shown"] += 1
                d["shown_rank"] += COMBO_RANK[next(
                    (i for i, c in enumerate(COMBOS) if {c[0], c[1]} == set(cards)), 0)]

    def _vpip(self, seat):
        d = self._stat(seat)
        if not d or d["hands"] < 8:
            return 0.50
        return d["vpip"] / d["hands"]

    def _pfr(self, seat):
        d = self._stat(seat)
        if not d or d["hands"] < 8:
            return 0.15
        return d["pfr"] / d["hands"]

    def _fold_rate(self, seat):
        d = self._stat(seat)
        if not d or (d["calls"] + d["folds"]) < 6:
            return 0.40
        return d["folds"] / (d["calls"] + d["folds"])

    def _is_station(self, seat):
        d = self._stat(seat)
        if not d or d["hands"] < 15 or d["calls"] < 4:
            return False
        return self._vpip(seat) >= 0.88 and self._pfr(seat) <= 0.03 and self._fold_rate(seat) <= 0.05

    def _is_tight(self, seat):
        d = self._stat(seat)
        if not d or d["hands"] < 10:
            return False
        return self._vpip(seat) <= 0.42

    def act(self, s: State) -> dict:
        try:
            return self._decide(s)
        except Exception as e:
            print(f"bot error: {e!r}", file=sys.stderr)
            return check() if s.can_check else fold()

    def _parse_history(self, s):
        """Return per-seat preflop action flags and postflop aggression info."""
        pre = {i: {"raises": 0, "calls": 0, "checked": False, "faced_raise": False} for i in range(self.n)}
        post_aggr = {i: [] for i in range(self.n)}  # (street, board_len, action)
        post_call = {i: [] for i in range(self.n)}
        raises = 0
        street = "preflop"
        for h in s.history:
            st = h.get("street", "preflop")
            seat = h.get("seat")
            a = h.get("action")
            amt = h.get("amount", 0)
            if seat is None or seat >= self.n:
                continue
            if st == "preflop":
                if a in ("raise", "allin"):
                    pre[seat]["raises"] += 1
                    raises += 1
                    for other in pre:
                        if other != seat:
                            pre[other]["faced_raise"] = True
                elif a == "call":
                    pre[seat]["calls"] += 1
                elif a == "check":
                    pre[seat]["checked"] = True
            else:
                if a in ("raise", "allin"):
                    post_aggr[seat].append((st, len(s.board), amt))
                elif a == "call":
                    post_call[seat].append(st)
            street = st
        return pre, post_aggr, post_call, raises

    def _range_for(self, seat, pre, board):
        """Combo indices consistent with this opponent's preflop actions."""
        p = pre[seat]
        vpip = self._vpip(seat)
        pfr = self._pfr(seat)
        if p["raises"] >= 2:
            cutoff = 0.07
        elif p["raises"] == 1:
            cutoff = min(0.26, max(0.10, pfr * 1.8))
            if vpip >= 0.85:
                cutoff = 0.20
        elif p["calls"] > 0 and p["faced_raise"]:
            cutoff = min(0.96, max(0.38, vpip * 0.95))
        elif p["calls"] > 0:
            cutoff = min(0.90, max(0.45, vpip))
        elif p["checked"] and len(board) > 0:
            cutoff = 0.98
        else:
            cutoff = 0.98
        lo = int((1.0 - cutoff) * len(COMBOS_BY_RANK))
        return COMBOS_BY_RANK[lo:], cutoff

    def _post_filter(self, seat, post_aggr, post_call):
        """Return (min_strength_tuple, allow_draws) for opponent's postflop actions."""
        if post_aggr.get(seat):
            tight = self._is_tight(seat)
            if tight:
                return (2,), False
            vpip = self._vpip(seat)
            if vpip <= 0.60:
                return (1, 7), True
            return (1, 0), True
        if post_call.get(seat) and not self._is_station(seat):
            if self._is_tight(seat):
                return (1, 0), True
            return None, False
        return None, False

    def _equity(self, s, live_seats, pre, post_aggr, post_call, sims=None):
        """Monte Carlo equity vs action-filtered opponent ranges."""
        hole = s.hole_cards
        board = list(s.board)
        used = set(hole) | set(board)
        deck = [c for c in DECK if c not in used]
        need = 5 - len(board)
        opponents = []
        for seat in live_seats:
            if seat == s.seat:
                continue
            idxs, _ = self._range_for(seat, pre, board)
            filt, draws = self._post_filter(seat, post_aggr, post_call)
            opponents.append((idxs, filt, draws))
        if not opponents:
            return 1.0
        if sims is None:
            sims = 160 if len(opponents) <= 2 else 110
        rng = self.rng
        wins = 0.0
        done = 0
        for _ in range(sims):
            draw = rng.sample(deck, need)
            full_board = board + draw
            used_now = used | set(draw)
            opp_hands = []
            ok = True
            for idxs, filt, draws_ok in opponents:
                hand = None
                for _try in range(14):
                    c1, c2, _ = COMBOS[idxs[rng.randrange(len(idxs))]]
                    if c1 in used_now or c2 in used_now:
                        continue
                    if filt is not None:
                        st = best7([c1, c2] + full_board)
                        if not _strength_fits(st, filt[0], filt[1] if len(filt) > 1 else 0):
                            if not (draws_ok and _has_draw([c1, c2], full_board)):
                                continue
                    hand = (c1, c2)
                    break
                if hand is None:
                    ok = False
                    break
                opp_hands.append(hand)
                used_now = used_now | {hand[0], hand[1]}
            if not ok:
                continue
            me = best7(list(hole) + full_board)
            best_opp = max(best7(list(h) + full_board) for h in opp_hands)
            if me > best_opp:
                wins += 1.0
            elif me == best_opp:
                wins += 0.5
            done += 1
        return wins / done if done else 0.5

    def _decide(self, s: State) -> dict:
        live_seats = [i for i, f in enumerate(s.folded) if not f]
        opps = max(1, len(live_seats) - 1)
        if len(s.players) == self.n:
            self.seat_to_pid = {i: s.players[i] for i in range(self.n)}
        pre, post_aggr, post_call, raises = self._parse_history(s)
        eq = self._equity(s, live_seats, pre, post_aggr, post_call)
        if s.street == "preflop":
            return self._preflop(s, live_seats, pre, raises, eq)
        return self._postflop(s, live_seats, pre, post_aggr, post_call, raises, eq)

    def _raise_size(self, s, frac, mult_bb=0):
        pot = s.pot
        base = s.my_bet + s.to_call + max(int(pot * frac), mult_bb * self.bb)
        return s.clamp_raise(base)

    def _hand_eq(self, cards, n):
        return PREFLOP_EQ[_hand_key(cards[0], cards[1])][min(n, 5) - 1] / 1000.0

    def _preflop(self, s, live_seats, pre, raises, eq) -> dict:
        bb = self.bb
        pos = s.seat
        pot = s.pot
        to_call = s.to_call
        stack = s.my_stack
        pot_odds = to_call / (pot + to_call) if to_call > 0 else 0.0
        bb_call = to_call / max(1, bb)
        e1 = self._hand_eq(s.hole_cards, 1)
        en = self._hand_eq(s.hole_cards, max(1, len(live_seats) - 1))
        opps_live = [i for i in live_seats if i != s.seat]
        stations = [i for i in opps_live if self._is_station(i)]
        tight_blinds = sum(1 for i in opps_live if self._is_tight(i))
        r1, r2 = sorted((_RV[c[0]] for c in s.hole_cards), reverse=True)
        suited = s.hole_cards[0][1] == s.hole_cards[1][1]
        spec = (r1 == r2 and r1 <= 9) or (suited and (r1 - r2) <= 3 and r1 <= 11)

        # Unopened pot: open/steal based on heads-up equity
        if raises == 0:
            thresholds = {0: 0.58, 1: 0.60, 2: 0.59, 3: 0.56, 4: 0.54, 5: 0.52}
            th = thresholds.get(pos, 0.56)
            if tight_blinds >= 1 and pos >= 4:
                th -= 0.02
            if stations and pos >= 4:
                th += 0.03
            if s.can_raise and e1 >= th:
                size = 3.0 if pos <= 3 else 2.6
                if stations:
                    size += 0.5
                return s.clamp_raise(max(s.min_raise, int(size * bb) + to_call))
            if to_call == 0:
                return check()
            if to_call <= bb and (en >= 0.24 or spec) and stack > 20 * bb:
                return call()
            return fold()

        # Identify the aggressors (raised preflop)
        aggressors = [i for i in opps_live if pre[i]["raises"] > 0]
        if not aggressors:
            aggressors = opps_live
        # Equity against the raiser(s)' ranges
        eq_vs = self._equity(s, aggressors[:2] + [s.seat], pre, {}, {}, sims=120)
        last_raise_seat = None
        for h in reversed(s.history):
            if h.get("street") == "preflop" and h.get("action") in ("raise", "allin"):
                last_raise_seat = h.get("seat")
                break
        eq_last = self._equity(s, [last_raise_seat, s.seat] if last_raise_seat is not None else live_seats,
                               pre, {}, {}, sims=120)

        if raises >= 2:
            if eq_last >= 0.62 and s.can_raise:
                return self._raise_size(s, 1.0, 3)
            if eq_last >= pot_odds + 0.045 and bb_call <= 14:
                return call()
            return check() if s.can_check else fold()

        # Single raise: 3-bet for value, call with profit, else fold
        if eq_vs >= 0.66 and s.can_raise:
            return s.clamp_raise(max(s.min_raise, s.my_bet + to_call + int(pot * 0.95)))
        margin = 0.035
        if spec and bb_call <= 5 and stack / max(1, pot) > 6:
            margin -= 0.035
        if pos >= 4:
            margin -= 0.015
        if stations and en >= 0.26:
            margin -= 0.02
        if eq_vs >= pot_odds + margin:
            return call()
        if pos == 1 and bb_call <= 1.0 and eq_vs >= pot_odds + 0.01:
            return call()
        return check() if s.can_check else fold()

    def _postflop(self, s, live_seats, pre, post_aggr, post_call, raises, eq) -> dict:
        pot = s.pot
        to_call = s.to_call
        stack = s.my_stack
        bb = self.bb
        pot_odds = to_call / (pot + to_call) if to_call > 0 else 0.0
        street = s.street
        opps_live = [i for i in live_seats if i != s.seat]
        stations = [i for i in opps_live if self._is_station(i)]
        all_stations = bool(opps_live) and len(stations) == len(opps_live)
        tight_count = sum(1 for i in opps_live if self._is_tight(i))
        my_aggr = bool(post_aggr[s.seat])

        if to_call > 0:
            # Value raise over a bet
            if s.can_raise and eq >= 0.80 and raises < 3:
                frac = 1.0 if (all_stations or stations) else 0.75
                return self._raise_size(s, frac, 2)
            margin = 0.025 if street == "river" else 0.015
            if all_stations:
                margin = 0.005
            elif tight_count == len(opps_live):
                margin = 0.045
            # implied odds on earlier streets
            if street in ("flop", "turn") and stack > pot * 2 and to_call <= pot * 0.5:
                margin -= 0.015
            if eq >= pot_odds + margin:
                return call()
            return fold()

        # Checked to us: value bet or bluff
        if not s.can_raise:
            return check()
        spr = stack / max(1, pot)
        # Calling stations never fold: shove when equity vs their calling range is strong
        if stations:
            non_stations = [i for i in opps_live if i not in stations]
            eq_st = self._equity(s, stations + [s.seat], pre, post_aggr, post_call, sims=120)
            th = 0.60 if len(stations) == 1 else 0.63
            if street == "river":
                th -= 0.03
            if non_stations:
                th += 0.03
            if eq_st >= th:
                return all_in()
            if not non_stations:
                return check()

        val_eq = 0.70 if street != "river" else 0.64
        if stations:
            val_eq -= 0.05
        if eq >= val_eq:
            frac = 0.75 if (stations or my_aggr) else 0.60
            if street == "river" and eq >= 0.85 and spr <= 2.5:
                frac = 1.2
            return self._raise_size(s, frac, 5)

        # Bet big enough to fold out one-pair hands from tight opponents
        if not stations and tight_count >= 1:
            fold_rate = max((self._fold_rate(i) for i in opps_live), default=0.4)
            p_bluff = 0.55 if (eq < 0.62 and tight_count == len(opps_live)) else 0.25
            p_bluff *= min(1.0, fold_rate / 0.35 + 0.3)
            if random.random() < p_bluff:
                return self._raise_size(s, 0.80, 5)
        return check()


if __name__ == "__main__":
    run(MyBot())
