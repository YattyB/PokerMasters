# Starter Bot — Current Status, Requirements, and How to Run

Work root: `/home/imongi/Work/PokerBotLeague/college-poker-bot-league/starter-kit`

## What is here

| Path | What it is |
|---|---|
| `mybot/` | **Current bot (v16a)** — the version packaged in `mybot.zip` |
| `mybot.zip` | Upload archive matching `mybot/` (4 files at zip root, 9.4 KB; 28 KB uncompressed) |
| `mybot_old/` | Untouched starter bot from git HEAD, used as baseline opponent |
| `mybot_v8/` | Earlier v8 snapshot, kept for comparisons |
| `localplay.py` | Practice harness (not the official nightly engine) |
| `BOT_DOCS.md` | Official rules, protocol, and upload API |

The nightly hand logs live in the repo root as `night_3.zip` and `night_4.zip`. The extraction/simulation/validation scripts built during testing are in `/tmp/opencode/` (temporary, **not** shipped in the bot).

## Packages you need

**No pip packages are required.** The bot uses only the Python standard library plus the three local modules in `mybot/`:

- `random`, `sys`, `json`, `typing`, `__future__` (all stdlib)
- local: `pokerbot.py`, `equity.py`, `preflop.py`

The league sandbox allows **only** the Python standard library, `numpy`, and `pokerkit` (Python 3.12, Debian 13). The current bot uses none of the extra packages; they are not installed in this environment and are not needed.

Install/check:

```bash
# Python 3.8+ (this machine has Python 3 via Homebrew; `python` is NOT on PATH, use `python3`)
sudo apt install python3 zip unzip curl    # Debian/Ubuntu
# or: brew install python                  # macOS

python3 --version
```

The league sandbox launches the bot with `python bot.py`, so make sure `python` exists in the upload sandbox (the league engine provides it; locally use `python3`).

Secret needed for upload: `LEAGUE_TOKEN` in your environment. Put it in `.env` in the project root (`LEAGUE_TOKEN=...`), which is ignored by `.gitignore`. Never print, commit, or paste it into this repo or README.

## How the bot runs

The league engine starts `python bot.py` and speaks **protocol v1**: one JSON object per line on stdin, one JSON reply per line on stdout. `mybot/bot.py` ends with `run(MyBot())`, which wires these callbacks from `pokerbot.py`:

- `on_start(info)` — once per session (100 hands, fresh process each session)
- `on_hand_start(hand)` — hole cards, seat ids, button
- `act(state)` — one decision, 1s limit (10s time bank per session, ~100 ms/hand average)
- `on_hand_end(result)` — payoffs, action history, showdown cards

A match is 6 sessions of 100 hands (600 hands); `p0..p5` ids stay stable within a match but mean nothing across matches. Nothing saved to disk carries over; only files in the zip are available (read-only). Debug output must go to **stderr only** (`bot.py` prints `bot error: ...` to stderr on exceptions).

Sandbox limits: 50 MB zipped, 200 MB unzipped, 1 GB RAM, 1 CPU, no GPU, no internet.

### Bot design (v16a)
- `preflop.py`: `PREFLOP_EQ`, 169 hand classes × 1–5 opponents (precomputed from random deals, scaled by 1000).
- `equity.py`: 7-card evaluator + Monte Carlo equity (220 sims heads-up, 160 multiway).
- `bot.py`:
  - Estimates VPIP, PFR, and postflop fold rate **online** from `history`/`shown`, keyed by anonymous `p0..p5` ids (no team names, no night-log data, no hardcoded opponent parameters). Falls back to defaults on small samples.
  - Uniform opponent-card prior (strict range filtering was removed after night-4 testing showed it hurt).
  - Fold-rate-adaptive value betting and reduced bluff frequency.
  - Calling-station exploit: triggers only on observed VPIP ≥ 0.90 and postflop fold rate ≤ 0.03 (≥15 hands, ≥4 calls), regardless of team identity.
  - Deterministic RNG (`random.Random(2026)`).

## Local commands

```bash
cd /home/imongi/Work/PokerBotLeague/college-poker-bot-league/starter-kit

# Practice against house bots
python3 localplay.py mybot --deals 500

# Head-to-head vs untouched starter (~3 min for 1000 deals; ~29 ms/hand)
python3 localplay.py mybot mybot_old --deals 1000

# Rebuild the upload zip (must run from inside mybot/ so paths are at zip root)
rm -f mybot.zip
(cd mybot && zip -q ../mybot.zip bot.py pokerbot.py equity.py preflop.py)
unzip -l mybot.zip

# Verify an unpacked copy of the zip
rm -rf /tmp/ziptest && mkdir -p /tmp/ziptest
unzip -q mybot.zip -d /tmp/ziptest
python3 localplay.py /tmp/ziptest --deals 100
```

## What we did so far

1. Cloned the repo, read `BOT_DOCS.md`, measured baseline starter: `+7,178 mbb/hand` (500 deals).
2. Iterated `mybot/bot.py` against `localplay.py` house bots. Fixed major bugs (`all_in` import, missing `run(MyBot())`, `pos`, `_post_filter` KeyErrors, missing `pre`/`post_call`, `self.stats.get(seat)` → `_stat(seat)`, and seat-based vs pid-based opponent stats).
3. Added precomputed preflop equity, adaptive station exploit, and online opponent stats → house-bot head-to-head **+22,516 vs +7,090 mbb/hand** over 1000 deals (0 timeouts/invalid/crashes).
4. User added `night_4.zip` (90 tables, 54,000 hands, 54 teams). Built `/tmp/opencode/night4_extract.py` to replay all hands through `localplay.play_hand` and build per-team empirical policies from **only each acting seat's own hole cards + public state** (7 mismatches / 54,000 = 99.99% fidelity), plus `/tmp/opencode/night4_sim.py` to simulate matches against 5 imitation opponents. Fixed a simulator bug that sent 6 `hand_start` events per hand.
5. Night-4 testing showed over-tight range filtering and heavy bluffing hurt against real teams; switched to uniform prior, reduced bluff probability (`0.55 → 0.22`), and made value betting fold-rate-adaptive → **v16a** (current). On 3 hand-picked night-4 lineups × 3 seeds, v16a averaged **+5,377 vs +3,834 mbb/hand**.
6. User flagged overfitting; added `night_3.zip` (70 tables, 42,000 hands, 42 teams, **zero** calling stations; 5 replay mismatches = 99.99%). Built `/tmp/opencode/night3_policies.pkl` and `/tmp/opencode/run_validation.py`, adding `--policies`, `--session-reset` (fresh bot process every 100 hands, matching league sessions), and `--station-check` to `night4_sim.py`. Results on **15 random 5-team matches/night × 600 hands**, paired `mybot` vs `mybot_old`, no parameter changes:

| night | mode | mybot | starter | diff ± 95% CI | wins | station fires |
|---|---|---|---|---|---|---|
| 3 | 100-hand reset | +2,273 | +1,848 | +425 ± 960 | 9/15 | 0/9,000 |
| 3 | continuous | +1,714 | +1,941 | −227 ± 1,094 | 9/15 | 0/9,000 |
| 4 | 100-hand reset | +4,725 | +3,977 | +749 ± 868 | 12/15 | 460/9,000 |
| 4 | continuous | +4,229 | +4,033 | +196 ± 1,155 | 8/15 | 243/9,000 |

**Honest conclusion:** the large gains on hand-picked lineups were largely overfit — on random held-out lineups the edge is small and the 95% CIs cross zero. The station detector, however, generalized cleanly: it fired **only** in matches containing PumpNDump (night 4), with **0 false positives** across 18,000 night-3 hands and non-PumpNDump night-4 hands, even under 100-hand session resets. Continuous-stat testing overstated performance because the real league resets the bot every 100 hands.

## Pending

- Put your token in `.env` (`LEAGUE_TOKEN=your_token_here`), then load `.env` into your shell and upload:

```bash
cd /home/imongi/Work/PokerBotLeague/college-poker-bot-league/starter-kit
set -a; source .env; set +a
curl -H "Authorization: Bearer $LEAGUE_TOKEN" -F file=@mybot.zip https://league.pokerbotleague.com/api/submit
curl -H "Authorization: Bearer $LEAGUE_TOKEN" https://league.pokerbotleague.com/api/me/submissions
```

On failure, read the match report (`GET /api/me/matches/{id}/hands`, `/stderr`, submission report), fix, rezip, and re-upload (5 minutes between uploads, 20 per day).

Open decision: either run ~60 matches/night to tighten the confidence interval with parameters frozen, or use night-3 + night-4 cross-validation to retune a smaller, more robust parameter set before uploading.
