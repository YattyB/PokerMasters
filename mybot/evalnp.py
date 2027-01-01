"""Vectorised 7-card evaluator. A card is one bit (rank + 13*suit); a hand is the OR of its bits."""
import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"

_n = np.arange(8192)
POP = np.array([bin(i).count("1") for i in range(8192)], np.int64)


def _top(k):
    out = _n.copy()
    for i in range(8192):
        m = i
        while bin(m).count("1") > k:
            m &= m - 1
        out[i] = m
    return out


TOP1, TOP2, TOP3, TOP5 = _top(1), _top(2), _top(3), _top(5)
STRAIGHT = np.zeros(8192, np.int64)
for _h in range(3, 13):
    _need = 0b1000000001111 if _h == 3 else 0b11111 << (_h - 4)
    STRAIGHT[(_n & _need) == _need] = _h


def card(c):
    return 1 << (RANKS.index(c[0]) + 13 * SUITS.index(c[1]))


def evaluate(h):
    """h: int64 array of hand bit masks. Returns scores, higher is better (category = score >> 26)."""
    a, b, c, d = h & 8191, (h >> 13) & 8191, (h >> 26) & 8191, h >> 39
    any_ = a | b | c | d
    two = (a & b) | (a & c) | (a & d) | (b & c) | (b & d) | (c & d)
    three = (a & b & c) | (a & b & d) | (a & c & d) | (b & c & d)
    four = a & b & c & d
    v = TOP5[any_]
    v = np.where(two != 0, (1 << 26) | (two << 13) | TOP3[any_ & ~two], v)
    pairs = TOP2[two]
    v = np.where(POP[two] >= 2, (2 << 26) | (pairs << 13) | TOP1[any_ & ~pairs], v)
    v = np.where(three != 0, (3 << 26) | (three << 13) | TOP2[any_ & ~three], v)
    st = STRAIGHT[any_]
    v = np.where(st != 0, (4 << 26) | st, v)
    fl = np.where(POP[a] >= 5, a, 0) | np.where(POP[b] >= 5, b, 0) | np.where(POP[c] >= 5, c, 0) | np.where(POP[d] >= 5, d, 0)
    v = np.where(fl != 0, (5 << 26) | TOP5[fl], v)
    trip = TOP1[three]
    rest = two & ~trip
    v = np.where((three != 0) & (rest != 0), (6 << 26) | (trip << 13) | TOP1[rest], v)
    v = np.where(four != 0, (7 << 26) | (four << 13) | TOP1[any_ & ~four], v)
    sf = STRAIGHT[fl]
    return np.where(sf != 0, (8 << 26) | sf, v)
