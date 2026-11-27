# Paper trades against the backtest

This is not a live track record (D80). Paper trades are simulated forward trades on live prices, and nothing was traded; the backtest figure is an out-of-sample backtest result.

## Verdict

**The sample is too small to judge**: 0 closed paper trades. A verdict needs at least 30 closed trades over at least 3 months (PRD section 8, D80).

## Backtest

- Champion: `xgb/v2`
- Out-of-sample backtest win rate: 40.5%, from 617 events of folds 1-4 at or above the champion's threshold (the drift check's figure, D75)
- A trade is a win when it reaches its target; a timeout counts by its realised R

## Paper trades

- Counted (closed, from a scan, under `xgb/v2`): 0
- Wins: 0
- Mean R: none yet
- Still open: 0
- Left out, not from a scan: 0
- Left out, under another champion: none

## Counted trades

None yet. Paper trading starts after the January 2027 submission (sub-phase 5E, D80).

## Provenance

- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Event table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`
