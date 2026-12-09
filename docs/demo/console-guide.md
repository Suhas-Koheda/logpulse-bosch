# Console guide

## Start

```bash
.venv/bin/python -m logpulse.app.server --port 8054
```

Open <http://127.0.0.1:8054/>. Server binds to localhost. LLM is optional. With `LLM_PROVIDER=none`, `off`, no key, or provider failure, scoring + correlation + drift + recommendations + deterministic tree/rules explanations remain available.

## Analyze logs

Select a dataset with a matching frozen bundle. Choose known entity IDs or time range. Pasted raw lines only find entities already in canonical tables; they are not appended + not used to create newly trained models. Time queries use entity start time. Optional `now` limits events seen. Optional model restricts horizon + full model. Limit controls displayed/detail rows; it does not reduce which entities are scored beyond what `run_query` implements. LLM checkbox requests explanation + correlation + recommendation prose only; probabilities + risks + measured model evidence are unchanged.

Entity details show probability + risk per model, lead model, feature contributions, tree branch, event sequence + citations, correlation + drift, explanation + recommendation + fallback source + tool outputs. Risk counts + ordering + summary outputs come from `core.query`. No analysis action starts onboarding.

## Parse raw lines

Preview profile regex fields, timestamps, masked key, params, template, entities, labels + body. Parse failures identify whether line regex, timestamp, key, or other validation failed when available. Parsing does not mutate canonical data + does not train.

## Onboard / bundle

Provide an approved profile + raw file. Profile must define log regex, timestamp, entity grouping/key, labels, chronological split, horizons. Dataset name + paths + format come from profile. Validate raw + profile, contract tables, labels, splits, positive counts. Build + reuse fingerprinted bundle. Build point-in-time features, train-only variance/correlation selection, train + calibrate, readable tree, score test once, freeze artifacts. Progress + registered tool calls + pipeline output + errors are in job log. Re-onboarding rebuilds matching/forced bundle; unchanged fingerprint reuses. Can require several minutes + additional memory.

## Model card

Review profile, raw path + fingerprint, chronological split, bundle status, validation/test metrics, test-once output, val periods, label check, label info, template catalog + descriptions + train counts, readable trees, feature statistics, selected + dropped features + correlation pairs, drift reference, EDA summary. EDA is descriptive canonical event analysis + train-only feature selection, not label-driven model scoring. Cache invalidation follows dataset + fingerprint + EDA version.

## New log format

Provide file or directory. If directory, bounded listing can inspect companion CSV/README/JSON/YAML/XML; raw log contents are sampled separately; no arbitrary shell. LLM proposes declarative line regex, timestamp, severity/component/body fields, grouping key + window/session, masks, optional label source. Deterministic checks test sampled lines, timestamps + plausibility + ordering + key coverage + templates + revision. One revision may occur. Label source must be supplied + confirmed; `TODO`, unsupported timestamp, invalid key, or insufficient parse rate blocks a ready draft. Human reviews + edits draft, confirms split + horizons + risk settings + label source + insufficient-positive checks, approves only ready profile. Approval checks `onboardable_with_current_ingest`, referenced label file, unused target name, profile loading; onboarding separately checks parse rate + labels + chronological splits + minimum positives. Approval writes separate approved profile + does not train automatically + does not overwrite existing profile. Failed + draft profiles are not onboardable merely because JSON exists.

## Dataset advisor

Ask read-only questions about profile, split, templates, canonical events, entity timeline, frozen model evidence, correlation + drift. Advisor cites event + template ids when available + distinguishes observed evidence + model evidence + hypotheses + uncertainty. No arbitrary shell + no raw arbitrary file reads + no label reads + no training + no remediation.

## Jobs

Long work returns job id. Poll `/api/job-logs/<id>` for persistent JSON-lines trace + `/api/jobs/<id>` for in-memory status + result + log. Provider switches, tool names + bounded outputs, schema validation + fallback are visible. Persistent logs survive refresh/restart; in-memory job status does not. Errors are shown, not converted to success.

## Related architecture

- [Onboarding + EDA](../architecture/onboarding-and-eda.md)
- [LangGraph components](../architecture/langgraph-components.md)
- [Day 2 workflow](milestone-3.md)
