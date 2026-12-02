# Phase 2 trail: from the Phase 1 logs to the fixes

Both batches ran the 22 inputs in `tests/inputs.jsonl` on `gemini-3.5-flash-lite`, on the night of 2026-12-02.

| Batch | Code | Evidence | ok | violations | failed | crashed |
|---|---|---|---|---|---|---|
| 1 | Phase 1 (tag `phase1`) | [evidence/batch1/](evidence/batch1/) ([CSV](evidence/batch1/batch_20261202-225905.csv)) | 7 | 2 | 0 | 13 |
| 2 | Phase 2 | [evidence/batch2/](evidence/batch2/) ([CSV](evidence/batch2/batch_20261202-225947.csv)) | 16 | 1 | 5 | 0 |

**Caveat: overlap.** Batch 2 started while batch 1 was still running (batch 1: 22:59–23:19; batch 2: 22:59–23:47). For about 20 minutes both were querying Overpass. Batch 1's four Overpass 429s (Too Many Requests), and batch 2's failures for Hampi, Springfield and Mumbai, fall in that window and may be partly caused by the overlap. Goa's failure (23:37) does not.

## The bug: one Overpass error crashes the whole run

**Symptom.** 13 of 22 Phase 1 runs ended `status=crashed` with no itinerary. In every one, plan, geocode and weather had already succeeded, and `find_places` (Overpass) raised. Mumbai ([run_20261202-230537-3c3bef.jsonl](evidence/batch1/run_20261202-230537-3c3bef.jsonl)):

```
# 6 +1788ms  TOOL_CALL  get_weather (129ms, ok)
# 7 +1816ms  TOOL_CALL  find_places (157ms, ERROR HTTPError: 502 Server Error: Bad Gateway)
# 8 +1818ms  ERROR  HTTPError: 502 Server Error: Bad Gateway
# 9 +1818ms  FINAL_OUTPUT  status=crashed
```

**Hypothesis.** Overpass is a free shared server. Under load it refuses or drops requests. `find_places` makes a single attempt and raises, so a temporary refusal becomes a crash.

**Log lines that confirmed it.**
- The errors were all transient server-side codes: 502 (7 runs), 429 (4), 504 (1, Reykjavik) and a dropped connection (Hyderabad). No 400, so the query itself was never rejected as wrong.
- 7 of the 13 failed in about 0.2 s (Delhi, Cherrapunji, Mumbai, Bangalor, Leh, New York, Goa). The successful `find_places` calls in the same batch took 78–137 s, so these requests were refused before any work was done. That rules out a slow or bad query.
- Failures and successes alternated through the batch (Jaipur got its places, Paris to Hyderabad crashed, Springfield got its places, …). They didn't depend on the city.
- Leh was re-run live on Phase 1 three more times; all three crashed the same way (502, 502, 504): [evidence/phase1_leh/](evidence/phase1_leh/).

**Fix** (`itinerary/agent.py`, `_find_places_with_retry`; `itinerary/tools.py`, `is_retryable`):
- Up to 4 attempts, rotating across 3 public Overpass endpoints (overpass-api.de, maps.mail.ru, overpass.kumi.systems) with short waits.
- Each attempt may take up to 150 s, above the slowest success seen (137 s in batch 1, 147 s in batch 2). The loop has a real 330 s deadline: each attempt's timeout is capped at the time left, and no attempt starts with under 30 s left.
- Retries happen only on 429, 502, 503, 504, timeouts and connection errors. A 400 (our query is wrong) fails at once.
- Each attempt is its own `tool_call` log line, plus a `decision` line saying why it retried.
- If every attempt fails, the run ends `status=failed` with each attempt's error, instead of a traceback.

**Fixes considered and rejected.**

| Option | Why not |
|---|---|
| Longer HTTP timeout | Most failures arrive in under 1 s, so a timeout never comes into play. |
| Retry the same endpoint only | In batch 2, the second server (maps.mail.ru) is what rescued Delhi, Leh, New York and Cairo. A different server helps more than waiting. |
| Catch the error and return "failed" | Stops the crash, but the traveller still gets nothing. It's kept only as the last resort after all retries. |
| No timeout at all | Could hang a run indefinitely. |

**After** (batch 2, same inputs, same model): **0 crashes.** 8 runs hit an Overpass error and recovered on a retry: Delhi, London, Leh, New York, Reykjavik, Varanasi, Shillong and Cairo. London ([run_20261202-232334-cd95e1.jsonl](evidence/batch2/run_20261202-232334-cd95e1.jsonl)):

```
# 6 +   983ms  TOOL_CALL  find_places (159ms, ERROR 502 Bad Gateway)          overpass-api.de
# 7 +   984ms  DECISION  find_places retry: try again  (retryable error: HTTPError)
# 9 +  4556ms  TOOL_CALL  find_places (1572ms, ERROR 504 Gateway Time-out)   maps.mail.ru
#10 +  4557ms  DECISION  find_places retry: try again  (retryable error: HTTPError)
#11 + 96346ms  TOOL_CALL  find_places (81788ms, ok)                          overpass-api.de
#14 + 97865ms  CHECK  passed=True
#15 + 97865ms  FINAL_OUTPUT  status=ok
```

Of the 13 cities that crashed in Phase 1, 9 produced a checked plan in Phase 2. Four runs (Hampi, Springfield, Mumbai, Goa) still got no places after all 4 attempts: each ended with overpass.kumi.systems timing out at 150 s. They end as a clean `failed` with a plain-English message, every attempt in the log.

**Tests** (`tests/test_agent_offline.py`): a 502 is retried on the next endpoint and both attempts are logged; all attempts failing gives a clean `failed`; a 400 is not retried; a fake clock proves the loop stays inside the 330 s budget.

## The feature: sparse-data mode

**Symptom.** Phase 1 sends every place it finds to the model and asks for 3–5 stops per day, whatever is actually usable. Springfield ([run_20261202-230308-ea9d97.jsonl](evidence/batch1/run_20261202-230308-ea9d97.jsonl)) found 29 places, all outdoors, on a day with 81% rain chance. The model returned no days at all:

```
{"days": [], "notes": "All available parks and nature spots in Springfield for 2026-12-03 are
 classified as outdoor=yes, but the rain chance is 81% ... Therefore, no itinerary can be generated."}
CHECK passed=False   dates [] != requested ['2026-12-03']
```

**Hypothesis.** Phase 1 never counts how many places are usable (indoor, or outdoor on a dry day) before planning. With too few, a single plan can only leave days empty or break a rule, and the traveller gets a failed check instead of an explanation or a usable plan.

**Fix** (`itinerary/agent.py`, `usable_places`, `time_required` and the sparse branch):
- Code counts the usable places first and logs the decision (`plan mode: normal` or `sparse`, with the counts).
- None usable: the run ends `failed` with a clear reason, without a model call. Reykjavik in batch 2: *"every place found is outdoors and it is rainy on all requested days"*.
- Fewer than 3 per day: one model call returns two options, **A) relaxed** over all requested days and **B) ideal day(s)** with every place on as few days as possible. Code checks both.
- Output starts with *places to visit* and *time required*, computed in code from a per-category visit-time table.

**After.** Leh in batch 2 ([run_20261202-232723-226f1c.jsonl](evidence/batch2/run_20261202-232723-226f1c.jsonl)):

```
#10 + 54594ms  DECISION  plan mode: sparse: two options  (2 usable places for 2 day(s); a normal plan needs 6;
                         1 outdoor places skipped (rain on every day))
#12 + 56065ms  CHECK  passed=True
```

(In this batch, Phase 1's Leh run crashed on Overpass before planning, as did three live re-runs, so the like-for-like Phase 1 Leh case is not in the logs. Springfield shows the same gap.)

**Rejected.** A second model call for the second option: it doubles quota use.

**Tests:** two checked options for sparse data; the compact option must use every place; the relaxed option still obeys the rain rule; enough places keeps the normal single plan.

## Other changes in Phase 2

- **Weather retry.** `get_weather` (Open-Meteo) retries 3 times on the same transient errors. One 503 is enough to crash a run without it.
- **Ambiguous city names.** When the top geocoding result has a namesake in another country, the log and output say so. Cairo in batch 2 resolved to Cairo, Illinois, and the output lists Cairo, Egypt, with a hint to add the country.
- **Model quota.** A daily-quota 429 from Gemini now raises at once (`QuotaExhausted`) and `run_batch.py` stops, instead of retrying a request that cannot succeed that day.
- **UTF-8 output**, so non-Latin names (Tokyo, Kyoto) print on Windows consoles.
- **Plain-English output.** Failures print why and what to try next; the raw error stays in the log.

## Found, not fixed

- **Cairo: the relaxed option returned one day for a 2-day trip** ([run_20261202-234514-3ed3a1.jsonl](evidence/batch2/run_20261202-234514-3ed3a1.jsonl)). With 1 usable place, the model put it on one date and omitted the other; the checker caught it (`dates ['2026-12-03'] != requested [...]`), so the run ended `violations`, not a false pass. A likely fix is to build the relaxed option's days in code and only ask the model for the order.
- **Ambiguity is flagged, not resolved.** "Cairo" still plans for Illinois by default; the traveller has to add the country.
