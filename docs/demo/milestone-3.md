# Day 2: predict, correlate, recommend

## Five cooperating roles

- EDA: canonical event summaries + train-only candidate feature selection.
- Model Training: approved profile + raw log -> checked canonical tables + labels + features + calibrated frozen horizon/full models + test score + manifest.
- Prediction: known entities/time range -> frozen probabilities + risk + feature contributions + readable tree + drift; no training.
- Correlation: nearby entities + shared uncommon templates + pairwise timing -> incident-candidate groups; no root-cause claim.
- Recommendation: model + correlation + drift + optional advisor -> cautious action + reason + confidence + expected impact + evidence.

## Onboard

Validate profile + raw log -> profile-specific parsing -> templates -> canonical event/entity/link tables -> separate labels -> chronological splits + label checks -> point-in-time features -> train-only feature selection -> train + calibrate + threshold + tree -> score test once -> freeze matching fingerprint. Unchanged matching bundle is reused; force re-onboarding rebuilds. Analysis refuses a missing/mismatched bundle.

## Analyze

1. Start app on port 8054; choose ready dataset.
2. Select known entities or time range, optional model + limit + `now`; or paste lines that find known entities.
3. Review per-model probability + risk + feature + tree evidence + event citations.
4. Review correlation group + measured pairwise links + shared templates + confidence + association-not-causation note.
5. Review recommendation + source + evidence + uncertainty + expected impact + safe next check.
6. Toggle LLM. Advisor reads prediction + event + correlation + drift + template context + nearest-normal/example evidence when available. Schema + citation checks + one corrective retry + provider fallback keep output safe. LLM cannot change numeric scores + cannot execute recommendation + cannot train + cannot write arbitrary files + cannot call arbitrary shell.

## Fallback

LLM off/unavailable/invalid: numeric output unchanged; show deterministic tree + correlation rules + recommendation rules + note. Pipeline output does not silently claim LLM success. Failure reasons + tool outputs are visible in job + per-entity output when available.

## Architecture

- `docs/architecture/agent-workflow.md`
- `docs/architecture/langgraph-components.md`
- `docs/architecture/onboarding-and-eda.md`

Correlation confidence is heuristic evidence strength + not calibrated root-cause probability. Recommendation confidence describes evidence strength + not model anomaly probability. Expected impact is qualitative + not measured recovery time.
