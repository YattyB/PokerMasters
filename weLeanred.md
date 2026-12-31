# What We Learned — College Poker Bot League, Night 4

## 1. The data (without reading JSON)

- `README.txt` + `tables.json` + 90 gzipped JSONL files in `tables/rRR_tTT.jsonl.gz`.
- 10 rotations (`r00`–`r09`) × 9 tables (`t00`–`t08`) = 90 files; each file has **600 hands** (100 deals × 6 rotations), so **54,000 hands total**.
- 54 teams, **6,000 hands per team**; `"scored": false` never occurs (all seats scored).
- Each hand object has: `hand`, `deal`, `rotation`, `board`, `hole_cards` (all 6 seats), `payoffs`, `history`, `shown`, `players` (seat index → table id `p0`–`p5`), `type: hand_end`.
- **Critical mapping:** `players` rotates with `rotation` (e.g. `['p5','p0','p1','p2','p3','p4']`). To attribute a payoff or action to a team, map `int(pid[1:])` into that round/table's `tables.json` `players` dict — *not* the action-seat index.
- Fixed table geometry: seat 0 = small blind 50, seat 1 = big blind 100, first preflop actor = seat 2 (UTG), 100-BB (10,000-chip) effective stacks.
- 652,539 actions: preflop 378,967 → flop 148,257 → turn 80,597 → river 44,718; fold 252,099, call 156,377, raise 150,735, check 93,328.
- 29.4% of hands reach showdown (15,861 / 54,000). Zero-sum payoffs: mean 0, SD 2,773, range -10,000 to +40,000.
- Per-file chips moved ranges from 0.84M to 10.5M, with large differences in showdown rate — table lineups matter a lot.

## 2. Results (6,000 hands per team)

| Rank | Team | Net chips | BB/100 |
|---|---|---:|---:|
| 1 | whyando | +1,703,645 | +2.84 |
| 2 | child_pokers | +1,671,466 | +2.79 |
| 3 | gato | +1,050,296 | +1.75 |
| 4 | all_in | +935,141 | +1.56 |
| 5 | Gimme_Yo_Money | +891,688 | +1.49 |
| … | median team | +205,277 | +0.35 |
| 50 | Shirley's Revenge | -429,938 | -0.72 |
| 51 | SagikKolkata42 | -964,820 | -1.61 |
| 52 | Foldin' back to you | -2,245,681 | -3.74 |
| 54 | PumpNDump | -12,795,795 | -21.33 |

## 3. Strategy metrics and archetypes

Computed from `history` + `shown` + `payoffs`:
- **VPIP** = % of hands with a voluntary preflop call/raise; **PFR** = % with a preflop raise; **3-bet%** = raise when facing a prior preflop raise.
- **AF (postflop aggression)** = postflop raises / (postflop calls + checks).
- **Fold-to-bet%** = folds when facing a same-street raise; **Showdown%** = present in `shown`; **W@SD** = positive payoff at showdown; **BB/100** = total payoff / hands / 100.

| Style group | Bots | Mean BB/100 | Representative teams |
|---|---:|---:|---|
| Loose-passive caller | 9 | +0.83 | child_pokers, gato, Pig Having Deadlines |
| Hyper-LAG | 7 | +0.73 | whyando, Team Shifty and Divine, Passionfruit Matcha |
| Tight-nit | 24 | +0.37 | Bluff Overflow, YÒÓÒÓ, Matlabi, Quiet Edge |
| TAG / aggro-tight | 8 | +0.09 | all_in, NitGPT, ACR |
| Mixed / loose-aggro | 5 | -0.17 | CProCPlus, Shirley's Revenge, SagikKolkata42 |
| Never-fold maniac | 1 | -21.33 | PumpNDump |

**What actually won in this field:**

1. **Call down light against over-bluffers.** `child_pokers` (VPIP 74%, PFR 7%, AF 0.42) and `gato` (80% / 15% / 0.38) won 53–56% of showdowns and +2.79 / +1.75 BB/100. Loose-passive was the single best-performing archetype on average (+0.83).
2. **Constant pressure with fold equity.** `whyando` (VPIP 93%, PFR 44%, +2.84) and `Team Shifty and Divine` (87% / 45%, +1.48) won 31–33% of hands *without* showdown; `Passionfruit Matcha` (82% / 42%, AF 1.16) also profited.
3. **Tight-nits profited by folding**, not by winning pots: 24 of 54 bots had VPIP ≤ 35% and fold-to-bet ≥ 65%; `Matlabi` played only 6.2% of hands and folded to 99.7% of bets yet was +0.15 BB/100.
4. **Never folding is catastrophic.** `PumpNDump` had VPIP 97.3%, PFR 24.7%, **0.0% fold-to-bet**, 52.6% showdowns, won 100% of non-showdown hands (only when everyone else folded) but just **24.4% of showdowns** → -21.33 BB/100.
5. **Aggression without selectivity loses.** `un peco poco` (PFR 64%, 3-bet 15%) barely broke even (+0.40); `East Coast Bandits` (PFR 59%) and `brendan` (PFR 56%) lost; `Foldin' back to you` called down with only 35.4% showdown win rate (-3.74 BB/100).

**Bottom line:** the field was polarized between nits and maniacs. Either pressure relentlessly, or call down light against bluffs — never stop folding entirely and never pay off huge bets with weak hands.

## 4. "What if I just always go all-in?"

3,656 real 10,000-chip preflop shoves occurred in the logs (called 47.6%; shover mean +85 chips because shoves were selective with strong hands). Observed call-a-shove rates: PumpNDump 100%, Logan's Legion 83%, Shirley's Revenge 70%, CProCPlus 62%, Passionfruit Matcha 54%, whyando 32%, all_in 31%, child_pokers 22%, Quiet Edge 1.4%, Foldin' back to you 0%.

We simulated a 100-BB preflop shover acting first on all 54,000 real deals, with each opponent calling with the top `p`% of hands calibrated to their observed call-a-shove rate, and exact 7-card showdown evaluation:

| Strategy | BB/100 when shoving | BB/100 overall (incl. blinds on folds) | All fold | Win when called |
|---|---:|---:|---:|---:|
| Shove 100% of hands | -11.44 | -11.44 | 28.4% | 33.9% |
| Shove top 50% | -3.50 | -1.87 | 28.8% | 38.3% |
| **Shove top 25%, fold rest** | **+4.46** | **+0.92** | 28.3% | 42.7% |
| Shove top 10%, fold rest | +15.52 | +1.33 | 28.6% | 49.4% |
| Shove top 5%, fold rest | +16.33 | +0.59 | 27.5% | 49.9% |

- **Always shoving loses ~11.44 BB/100** (~-69k chips per 6,000 hands): 53rd of 54 bots, ahead only of PumpNDump. With five opponents, someone calls 71.6% of the time and a random hand wins only 33.9% of those all-in showdowns; blind steals cannot pay for that.
- **Shoving only the top 25% is marginally profitable**: +0.92 BB/100 overall (~+550k chips per 6,000 hands, 12th of 54), or +0.42 BB/100 (22nd of 54) when the top 25% is defined by Monte Carlo equity instead of Chen score. Top 10% gives ~+1.2–1.5 BB/100 overall across rankings.
- **Variance is huge**: SD 5,254 chips/hand for the top-25% strategy, so over a 6,000-hand night the 95% interval is **-0.41 to +2.24 BB/100** — a losing session is very likely even with a +EV strategy.
- The crucial difference from PumpNDump: shoving ~25% works only if you **fold the other 75%** instead of calling everything.

*Caveats:* simulation assumes the shover acts first, opponents' calling ranges follow their observed shove-call frequencies (Chen/equity percentile thresholds), and boards for hands that ended preflop are sampled deterministically from the remaining deck.

## 5. Artifacts generated

- `visualize.py` → `visuals/dashboard.html`, `leaderboard.png`, `file_heatmap.png`, `play_patterns.png`, `winrate_vs_profit.png`
- `pokerstats.py` → shared stats loader used by strategy analysis
- `strategy.py` → `visuals/strategy.html`, `strategy_map.png`, `style_groups.png`, `style_profiles.png`
- `allin_sim.py` → `visuals/allin_test.png`, `visuals/allin_top25.png`

Regenerate with `PYTHONPATH=/tmp/opencode/pylibs python3 visualize.py`, `... strategy.py`, `... allin_sim.py` (matplotlib was installed to `/tmp/opencode/pylibs`).
