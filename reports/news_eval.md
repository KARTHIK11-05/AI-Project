# News evaluation

Labelled set: 52 real Indian market news events, frozen, hash `2da86441b5b2f68866ce088ee2da58786bef97c62d3ea0f4ff78c6777b797ec0`.
Config hash: `42a97177b21b546e523d7bd8618ecc994c2ffda773492be76485f06bad7d188c`. Local model: `qwen3.5:9b`, temperature 0, unloaded before its run so the run starts cold (D64).

Sentiment and fundamentals are live-only context: they carry no backtest claim, because free sources give no point-in-time history (D9).

## Summary

| Run | Field | Correct | Accuracy |
| --- | --- | ---: | ---: |
| Majority baseline | category | 10 of 52 | 19.2% |
| Majority baseline | state | 42 of 52 | 80.8% |
| Majority baseline | severity | 27 of 52 | 51.9% |
| Verification | state | 52 of 52 | 100.0% |
| Rules alone | category | 45 of 52 | 86.5% |
| Rules alone | severity | 36 of 52 | 69.2% |
| Rules + qwen3.5:9b from a cold start | category | 47 of 52 | 90.4% |
| Rules + qwen3.5:9b from a cold start | severity | 38 of 52 | 73.1% |

Target: category accuracy at or above 93% (49 of 52), with verification reported beside it (PRD section 4). Best classifier: Rules + qwen3.5:9b from a cold start, 47 of 52 (90.4%), 2 stories short.

## Shortfall against the target

Rules + qwen3.5:9b from a cold start gives 47 of 52 stories the right category; the target needs 49. The stories it gets wrong:

| Event | Headline | Labelled | Answered |
| --- | --- | --- | --- |
| S04 | SEBI bars Gensol Engineering and its promoters over alleged diversion of loan funds | governance or scandal | regulatory or legal |
| S25 | IndusInd Bank CEO Sumant Kathpalia resigns, taking moral responsibility for accounting lapses | leadership change | governance or scandal |
| S28 | SEBI bars Subhash Chandra and Punit Goenka from board posts at listed companies | governance or scandal | regulatory or legal |
| S40 | IndiGo cancels hundreds of flights over a pilot shortage under new duty-time rules | operational disruption | regulatory or legal |
| S52 | Gensol Engineering promoters Anmol and Puneet Jaggi resign as directors | leadership change | governance or scandal |

The set is the classifier's only test, so the rules are not tuned on these misses (D60). The owner decides the next step: accept the figure as the floor, label a fresh set to score on, or try another local model (D60-D62).

## Verification

`agents.source_verifier:predict`: the state each event's sources support.

Predictor errors: 0 of 52 events.

| Field | Correct | Accuracy |
| --- | ---: | ---: |
| state | 52 of 52 | 100.0% |

### state

| Labelled \ answered | confirmed | developing | unconfirmed | Right |
| --- | ---: | ---: | ---: | ---: |
| confirmed | 42 | 0 | 0 | 42 of 42 |
| developing | 0 | 7 | 0 | 7 of 7 |
| unconfirmed | 0 | 0 | 3 | 3 of 3 |

### Misses

None.

## Classification

### Rules alone

`agents.event_classifier:predict`.

Predictor errors: 0 of 52 events.

| Field | Correct | Accuracy |
| --- | ---: | ---: |
| category | 45 of 52 | 86.5% |
| severity | 36 of 52 | 69.2% |

#### category

| Labelled \ answered | leadership change | executive death or tragedy | governance or scandal | corporate action | regulatory or legal | macro shock | operational disruption | other | Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leadership change | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 of 6 |
| executive death or tragedy | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 1 | 5 of 6 |
| governance or scandal | 0 | 0 | 4 | 0 | 2 | 0 | 0 | 1 | 4 of 7 |
| corporate action | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 10 of 10 |
| regulatory or legal | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 7 of 7 |
| macro shock | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 5 of 6 |
| operational disruption | 0 | 0 | 0 | 0 | 1 | 0 | 4 | 0 | 4 of 5 |
| other | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 4 | 4 of 5 |

#### severity

| Labelled \ answered | low | medium | high | critical | Right |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 6 | 1 | 0 | 0 | 6 of 7 |
| medium | 1 | 8 | 1 | 0 | 8 of 10 |
| high | 2 | 5 | 20 | 0 | 20 of 27 |
| critical | 1 | 1 | 4 | 2 | 2 of 8 |

#### Misses

| Event | Field | Labelled | Answered |
| --- | --- | --- | --- |
| S03 | category | governance or scandal | other |
| S03 | severity | high | low |
| S04 | category | governance or scandal | regulatory or legal |
| S04 | severity | critical | high |
| S08 | severity | critical | high |
| S09 | severity | medium | high |
| S12 | category | executive death or tragedy | other |
| S12 | severity | critical | low |
| S16 | category | macro shock | other |
| S16 | severity | high | low |
| S17 | severity | medium | low |
| S21 | severity | high | medium |
| S22 | severity | high | medium |
| S28 | category | governance or scandal | regulatory or legal |
| S28 | severity | critical | high |
| S37 | severity | high | medium |
| S38 | severity | critical | medium |
| S40 | category | operational disruption | regulatory or legal |
| S40 | severity | high | medium |
| S43 | severity | critical | high |
| S45 | severity | high | medium |
| S47 | category | other | regulatory or legal |
| S47 | severity | low | medium |

### Rules + qwen3.5:9b from a cold start

`agents.event_classifier:predict_with_llm`: the rules answer first; a story goes to the model only when no category rule, or two, match (D61).

Predictor errors: 0 of 52 events.

| Field | Correct | Accuracy |
| --- | ---: | ---: |
| category | 47 of 52 | 90.4% |
| severity | 38 of 52 | 73.1% |

#### category

| Labelled \ answered | leadership change | executive death or tragedy | governance or scandal | corporate action | regulatory or legal | macro shock | operational disruption | other | Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leadership change | 4 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 4 of 6 |
| executive death or tragedy | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 6 of 6 |
| governance or scandal | 0 | 0 | 5 | 0 | 2 | 0 | 0 | 0 | 5 of 7 |
| corporate action | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 10 of 10 |
| regulatory or legal | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 7 of 7 |
| macro shock | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 6 of 6 |
| operational disruption | 0 | 0 | 0 | 0 | 1 | 0 | 4 | 0 | 4 of 5 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 5 of 5 |

#### severity

| Labelled \ answered | low | medium | high | critical | Right |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 7 | 0 | 0 | 0 | 7 of 7 |
| medium | 1 | 6 | 3 | 0 | 6 of 10 |
| high | 0 | 5 | 22 | 0 | 22 of 27 |
| critical | 0 | 1 | 4 | 3 | 3 of 8 |

#### Misses

| Event | Field | Labelled | Answered |
| --- | --- | --- | --- |
| S04 | category | governance or scandal | regulatory or legal |
| S04 | severity | critical | high |
| S08 | severity | critical | high |
| S09 | severity | medium | high |
| S17 | severity | medium | low |
| S21 | severity | high | medium |
| S22 | severity | high | medium |
| S25 | category | leadership change | governance or scandal |
| S28 | category | governance or scandal | regulatory or legal |
| S28 | severity | critical | high |
| S37 | severity | high | medium |
| S38 | severity | critical | medium |
| S40 | category | operational disruption | regulatory or legal |
| S40 | severity | high | medium |
| S43 | severity | critical | high |
| S45 | severity | high | medium |
| S46 | severity | medium | high |
| S52 | category | leadership change | governance or scandal |
| S52 | severity | medium | high |

## Majority baseline

Every event given the most common label of each field: the floor a module must beat.

Predictor errors: 0 of 52 events.

| Field | Correct | Accuracy |
| --- | ---: | ---: |
| category | 10 of 52 | 19.2% |
| state | 42 of 52 | 80.8% |
| severity | 27 of 52 | 51.9% |

### category

| Labelled \ answered | leadership change | executive death or tragedy | governance or scandal | corporate action | regulatory or legal | macro shock | operational disruption | other | Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leadership change | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 of 6 |
| executive death or tragedy | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 of 6 |
| governance or scandal | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 of 7 |
| corporate action | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 10 of 10 |
| regulatory or legal | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 of 7 |
| macro shock | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 of 6 |
| operational disruption | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 of 5 |
| other | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 of 5 |

### state

| Labelled \ answered | confirmed | developing | unconfirmed | Right |
| --- | ---: | ---: | ---: | ---: |
| confirmed | 42 | 0 | 0 | 42 of 42 |
| developing | 7 | 0 | 0 | 0 of 7 |
| unconfirmed | 3 | 0 | 0 | 0 of 3 |

### severity

| Labelled \ answered | low | medium | high | critical | Right |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 0 | 0 | 7 | 0 | 0 of 7 |
| medium | 0 | 0 | 10 | 0 | 0 of 10 |
| high | 0 | 0 | 27 | 0 | 27 of 27 |
| critical | 0 | 0 | 8 | 0 | 0 of 8 |

### Misses

| Event | Field | Labelled | Answered |
| --- | --- | --- | --- |
| S01 | category | executive death or tragedy | corporate action |
| S02 | category | operational disruption | corporate action |
| S03 | category | governance or scandal | corporate action |
| S04 | category | governance or scandal | corporate action |
| S04 | severity | critical | high |
| S05 | category | operational disruption | corporate action |
| S06 | category | leadership change | corporate action |
| S06 | severity | medium | high |
| S07 | category | regulatory or legal | corporate action |
| S08 | category | regulatory or legal | corporate action |
| S08 | severity | critical | high |
| S09 | category | regulatory or legal | corporate action |
| S09 | severity | medium | high |
| S10 | category | regulatory or legal | corporate action |
| S11 | category | executive death or tragedy | corporate action |
| S11 | state | developing | confirmed |
| S11 | severity | critical | high |
| S12 | category | executive death or tragedy | corporate action |
| S12 | severity | critical | high |
| S13 | category | macro shock | corporate action |
| S14 | category | governance or scandal | corporate action |
| S15 | category | macro shock | corporate action |
| S16 | category | macro shock | corporate action |
| S17 | severity | medium | high |
| S18 | state | developing | confirmed |
| S19 | state | unconfirmed | confirmed |
| S20 | state | developing | confirmed |
| S21 | state | unconfirmed | confirmed |
| S22 | category | regulatory or legal | corporate action |
| S23 | category | governance or scandal | corporate action |
| S23 | state | unconfirmed | confirmed |
| S24 | category | leadership change | corporate action |
| S24 | severity | medium | high |
| S25 | category | leadership change | corporate action |
| S26 | category | leadership change | corporate action |
| S26 | severity | medium | high |
| S27 | category | leadership change | corporate action |
| S27 | severity | medium | high |
| S28 | category | governance or scandal | corporate action |
| S28 | severity | critical | high |
| S29 | state | developing | confirmed |
| S31 | category | executive death or tragedy | corporate action |
| S31 | severity | medium | high |
| S32 | category | executive death or tragedy | corporate action |
| S33 | category | executive death or tragedy | corporate action |
| S35 | category | other | corporate action |
| S35 | severity | low | high |
| S36 | severity | low | high |
| S37 | category | macro shock | corporate action |
| S38 | category | regulatory or legal | corporate action |
| S38 | severity | critical | high |
| S39 | category | operational disruption | corporate action |
| S39 | severity | medium | high |
| S40 | category | operational disruption | corporate action |
| S41 | category | regulatory or legal | corporate action |
| S42 | category | other | corporate action |
| S42 | severity | low | high |
| S43 | category | governance or scandal | corporate action |
| S43 | severity | critical | high |
| S44 | category | governance or scandal | corporate action |
| S44 | state | developing | confirmed |
| S44 | severity | critical | high |
| S45 | category | macro shock | corporate action |
| S46 | category | macro shock | corporate action |
| S46 | severity | medium | high |
| S47 | category | other | corporate action |
| S47 | severity | low | high |
| S48 | category | other | corporate action |
| S48 | state | developing | confirmed |
| S48 | severity | low | high |
| S49 | category | other | corporate action |
| S49 | state | developing | confirmed |
| S49 | severity | low | high |
| S50 | category | operational disruption | corporate action |
| S51 | severity | low | high |
| S52 | category | leadership change | corporate action |
| S52 | severity | medium | high |
