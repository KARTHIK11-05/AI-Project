# Research price snapshot

Research (the event table, the bake-off, the holdout, calibration, the SMC delta and the analog pool) and the tests that rebuild its results read this frozen copy of the price lake, never the live lake that the weekly refresh rewrites (D81).

- Prices up to: 2026-11-25
- Files: 4341 (price files and `universe.csv`)
- Snapshot digest (SHA-256): `728cb3593c96fc9ba0c2d5f9bea8603f63ffa2515fb34ad2a40a35ab1cc3590b`
- Frozen under: D81
- Quality gate on the copy: 4340 checked, 2816 clean, 879 used from a later date, 645 quarantined, 1 in the universe with no data

Check it with `python -m data.snapshot verify`.
