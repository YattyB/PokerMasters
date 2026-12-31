# WeLearnedInLife.md — Lessons from Building & Testing the Poker Bot

Everything learned while building `mybot` for the College Poker Bot League (night 3 and night 4 hand logs). Companion to `README.md` (setup/status) and `BOT_DOCS.md` (official rules).

## 1. League and protocol facts that actually matter

- Work root: `/home/imongi/Work/PokerBotLeague/college-poker-bot-league/starter-kit`.
- **A match = 6 sessions of 100 hands = 600 hands.** Each session is a **brand-new process**; in-memory stats reset every 100 hands. Opponent ids `p0..p5` stay stable across all 6 sessions of a match, mean nothing across matches, and are not team names (`BOT_DOCS.md:109-115`).
- 6-max NLHE, blinds 50/100, stacks 10,000, scored on mbb/hand, 1s/decision, 10s time bank per session (~100 ms/hand average).
- Sandbox: Python **3.12** on Debian 13; allowed imports are **stdlib, numpy, pokerkit only** (no scikit-learn). 50 MB zipped / 200 MB unzipped, 1 GB RAM, 1 CPU, no GPU, no internet.
- Engine runs `python bot.py`, JSON lines over stdin/stdout; **stdout is protocol only**, all debug must go to stderr.
- `LEAGUE_TOKEN` is required for `/api/submit` and `/api/me/submissions`; never print, commit, or save it. Upload limits: 5 min between uploads, 20/day.
- Zip must have `bot.py`, `pokerbot.py`, `equity.py`, `preflop.py` at the **root** (zip from inside `mybot/`). Current `mybot.zip` is 9.4 KB (28 KB uncompressed).

## 2. Poker/domain lessons from real league data

- **House bots ≠ real bots.** `house:tight` folds one pair to bets > 4 BB and `house:call` never folds. Early versions (v4–v9) were tuned to those exact rules (shoving/limping wide vs stations) and looked amazing on `localplay.py` (+34,726 mbb/hand), then underperformed on real night-4 imitation lineups. Never trust house-bot gains alone.
- **Teams change strategies between nights.** PumpNDump was tight in night 3 (VPIP 0.25, PFR 0.15, postflop fold-to-bet 0.53) and a pure calling station in night 4 (VPIP 0.97, PFR 0.25, f2b 0.00). IBEat You went from loose-passive (VPIP 0.94) in night 3 to tight in night 4. Anything keyed to team identity or last night's stats fails; **in-session behavioral adaptation is essential**.
- **Pure calling stations are rare but very profitable.** Night 3 had **zero** teams meeting `VPIP ≥ 0.90, postflop f2b ≤ 0.03`; night 4 had exactly one (PumpNDump, −21,326 mbb/hand). Adaptive detection (`hands ≥ 15`, `calls ≥ 4`, `vpip ≥ 0.90`, `f2b ≤ 0.03`) generalized cleanly: fired **only** in PumpNDump matches on night 4, **0 false positives** in 18,000 night-3 hands and non-PumpNDump night-4 hands, even under 100-hand resets. Exploit: limp/open wide preflop, jam value postflop, never bluff them.
- **Uniform opponent-card prior beats clever range filtering.** Narrow range filtering conditioned on coarse public actions hurt against real teams (their postflop betting ranges aren't what a simple model assumes). Uniform `COMBOS_BY_RANK` at 0.98 was more robust.
- **Bluffing too much bleeds vs tight/real opponents.** On night-4 L3, v15 took 839 raise actions (233 river raises) vs starter's 410 and lost −14.2 bb/action on river calls. Cutting `p_bluff` from `0.55/0.25` to `0.22/0.10` improved **all three** hand-picked lineups (L1 7,407→8,088; L2 6,364→7,045; L3 847→1,547).
- **Value betting should adapt to fold rates, not be fixed.** v15 lowered `val_eq` by 0.08 and sized 0.75 pot when observed avg fold-to-bet < 0.45. Tightening value thresholds further (v16b) hurt L2 and L3; keep the plateau, not the peak.
- **Preflop equity table is solid and general.** `PREFLOP_EQ` (169 classes × 1–5 opponents, scaled ×1000, generated from random deals in `/tmp/opencode/gen_preflop.py`, seed 20261231) has zero night-log dependence; it is the most trustworthy component.

## 3. Opponent modeling lessons

- **Key stats by stable pid, not seat.** Seat indices rotate every hand; seat-based stats mix 6 different opponents and destroy signal. Map `seat_to_pid = {i: players[i]}` from `hand_start`/`act`/`hand_end`, then `_stat(seat)` looks up `self.stats[pid]`.
- **Only call `on_hand_start` once per hand for our own bot** (at `at.index(0)`). Sending it for all 6 seats inflated `hands` 6× and broke `_vpip`/station detection in the night-4 simulator.
- **Small-sample defaults prevent early exploitation:** `_vpip` defaults 0.50 and `_pfr` 0.15 below 8 hands; `_fold_rate` defaults 0.40 below 6 postflop call+fold events; `_is_tight` needs ≥10 hands; `_is_station` needs ≥15 hands and ≥4 calls. With 100-hand sessions these thresholds are reachable but noisy early.
- **Continuous-stat testing is optimistic.** Both `localplay.py` and the original simulator ran one process for 2,400–3,000 hands, so opponent stats converged far better than the real 100-hand sessions. Session-reset validation is the faithful test; continuous results flattered the bot (night 3 continuous: −227 ± 1,094 vs +425 ± 960 with reset).
- **False positives can be checked offline.** Our `--station-check` in `/tmp/opencode/night4_sim.py` recomputes the bot's exact `_is_station` criteria from logged `history`/`shown` — no bot edits needed.

## 4. Testing methodology lessons (the big one: overfitting)

- **Replay-faithful imitation:** `night4_extract.py` replays each logged hand through `localplay.play_hand`, feeding back logged actions validated by `lp.validate`, and reconstructs the exact public `req` state at each decision. Fidelity check `pay != h['payoffs'] or len(hist) != len(logged)`: night 4 had 7/54,000 mismatches (99.99%), night 3 had 5/42,000 (99.99%). Matching payoffs prove the reconstructed `req` matches what real bots saw.
- **No hidden-card leakage:** `features(req)` uses only the acting seat's own `hole_cards` plus public `board/pot/to_call/history/seat/street`; `size_bucket` uses own bet + legal raise max. Full 12 cards in logs are used only to replay hands and label actions, never fed to any bot's decision.
- **Imitation limits:** per-team bucket policies are memoryless and don't model hidden information or adapt mid-match; they under-represent strong opponents. Treat them as one signal, not ground truth.
- **Cherry-picked lineups massively overfit.** Tuning on 3 hand-picked night-4 lineups gave +5,377 vs +3,834 (v16a), but 15 **random** 5-team matches/night × 600 hands (9,000 hands/night) with 100-hand resets gave only **+425 ± 960 (night 3)** and **+749 ± 868 (night 4)** — CIs cross zero. Most of the apparent edge was fitting selected matchups and noise; differences of ±500–1,000 mbb/hand over 6–9 runs are within noise (L1 across seeds ranged +6,237 to +9,938).
- **Always use paired seeds and report 95% CI + win rate**, not just mean mbb/hand. To halve CI, roughly 4× the matches (e.g. 60 matches/night).
- **Cross-validate by team splits** (tune on half the teams, evaluate on the other half, swap) before claiming any improvement.
- **Session resets are mandatory:** spawn a fresh `BotProcess` + `handshake(hands=100, time_bank_ms=10000)` every 100 hands, keep the same 5 opponent teams across 6 sessions (600-hand match), and sample new lineups per match.

## 5. Concrete benchmark numbers (mbb/hand)

| Test | mybot (v16a) | starter `mybot_old` | Notes |
|---|---|---|---|
| Starter baseline, 500 deals | +7,178 | — | `localplay.py mybot --deals 500` |
| v9 house-bot peak, 500 deals | +34,726 | — | later found overfit to house rules |
| House head-to-head, 1000 deals | +22,516 | +7,090 | 0 timeouts/invalid/crashes, ~29 ms/hand |
| Night-4 cherry-picked, 3 lineups × 3 seeds | +5,377 | +3,834 | 21,600 hands; overfit estimate |
| Night 3 held-out, 15 matches, 100-hand reset | +2,273 | +1,848 | diff +425 ± 960, 9/15 wins, 0 station fires |
| Night 3 held-out, 15 matches, continuous | +1,714 | +1,941 | diff −227 ± 1,094, 9/15 wins |
| Night 4 held-out, 15 matches, 100-hand reset | +4,725 | +3,977 | diff +749 ± 868, 12/15 wins, 460 station hands |
| Night 4 held-out, 15 matches, continuous | +4,229 | +4,033 | diff +196 ± 1,155, 8/15 wins, 243 station hands |

## 6. Engineering / environment gotchas

- `python` is **not** on PATH on this machine: `/bin/bash: line 1: python: command not found`. Use `python3` locally; the league sandbox provides `python` for `python bot.py`.
- Full CLI fixes along the way: missing `if __name__ == "__main__": run(MyBot())` caused 3 crashes; `NameError("name 'all_in' is not defined")`, `NameError("name 'pos' is not defined")`, `NameError("name 'pre' is not defined")`, `NameError("name 'post_call' is not defined")`, `KeyError(2/3/5)` from `_post_filter({})`, `ModuleNotFoundError: No module named 'preflop'` when testing v4 in `mybot_old`, and `self.stats.get(seat)` returning empty defaults instead of `_stat(seat)`.
- Simulator/script bugs fixed: `hand_start` 6× inflation; `new_session()` needed `nonlocal mybot` (not `global`); station-check shadowed deal loop variable `d` with Counter `d` (rename to `sd`); `parse()` for `station_hands=` must split `/` before `float`.
- Parameterize extraction with `NIGHT_BASE`/`NIGHT_OUT` env vars in `/tmp/opencode/night4_extract.py` (defaults unchanged for night 4); `night4_sim.py` has `--policies`, `--session-reset`, `--station-check`.
- `on_start` resets `self.stats` and `self.seat_to_pid`; `mybot/bot.py` catches exceptions in `act()` and returns `check()` or `fold()` while logging `bot error: ...` to stderr.

## 7. Rules of thumb for the next night

1. Never tune on house bots or 3 hand-picked lineups and call it an improvement — use random lineups from all teams + paired seeds + 95% CI.
2. Simulate 100-hand session resets; match id stability is within-match only.
3. Re-derive opponent behavior from the newest night's logs; assume familiar teams changed.
4. Keep precomputed tables (preflop equity) and online adaptive stats; avoid identity-based or hardcoded opponent parameters.
5. Only add a heuristic if it wins on **held-out** teams across both nights; ablate with paired seeds.
6. Before upload: rebuild `mybot.zip` from `mybot/`, verify `unzip -l` and an unpacked `localplay.py` run; set `LEAGUE_TOKEN` in the environment, submit, then check `/api/me/submissions` and match reports/stderr on failure.
