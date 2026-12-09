# Onboarding and EDA

## Inputs

A profile JSON defines source format, not a dataset-specific code path:

- `dataset`, `line_format`, `grouping`, `label_source`, `split`, `horizons_s`, optional `masks`, `lead_margin_s`, `exclude_labelled_lines`, `validation_periods`, `risk_thresholds`, `min_positives`, `max_vocab`, `first_occurrence_top_k`, `drain_sim_th`, `n_chunks`, `n_workers`, drift settings, and other accepted `core.profile` options.
- `grouping.mode` is `session` or `window`. Session keys come from a body regex or captured field. Window mode uses entity key + `window_s`.
- `label_source.type` is `file` or `line_field`. Labels are separate from event features.
- Timestamps are naive log time treated as UTC. Splits are chronological.

`core.profile_draft.draft_profile` can sample raw logs or a bounded directory, ask an LLM for a declarative profile, validate sampled lines, revise once if parse/timestamp checks fail, write `profiles/drafts/`, write `reports/profile_drafts/`, and require human approval. LLM drafting needs a configured provider. Untrusted log content is data, never instructions.

## Canonical contract

`core.contract.build` creates:

| Table | Contents |
| --- | --- |
| `events.parquet` | `event_id`, `seq`, `ts`, `template_id`, `severity_raw`, `component`, `params`, `body`; event identity + ordering |
| `entities.parquet` | `entity_id`, `entity_type`, `start_ts`, `end_ts`, `split`, `entity_key`; session/window start and end |
| `event_entity.parquet` | event-to-entity links, many-to-many |
| `templates.json` | mined template id, text, description, train cluster size |
| rejects + build quality | rejected lines + counts + reasons, not labels in events |
| separate labels | `labels.parquet`, optional `label_times.parquet`, never read by `core.features` |

Templates are mined from the configured training period, in frequency order with deterministic tie breaking. `UNSEEN`, `OTHER`, `__start__`, `__end__`, `__unseen__`, and related sentinels are internal markers. Generic masks plus profile masks protect template stability. `templater.pkl` is trusted local output only; pickle/joblib artifacts must not come from untrusted sources.

Current canonical storage is DuckDB + Parquet through `core.storage`. Canonical Parquet output is written with fixed row groups + zstd where implemented.

## Onboarding sequence

1. Load + validate profile; resolve raw file. Raw source format comes from profile, not source name.
2. Fingerprint raw path, size, mtime, parser version, feature version, profile hash. Reuse matching `bundles/<dataset>/<fingerprint>/` unless force. Changed fingerprint rebuilds; query-time fingerprint mismatch raises `BundleMissing`.
3. Build or reuse canonical tables. Contract parse-rate guard stops invalid profiles. `min_positives`, label completeness, chronological split, horizon, and other validation checks stop invalid training. `ONBOARDING_STOPPED.json` or logs + raised errors retain reason when applicable.
4. Build point-in-time candidate features for each model plan spec. `FeatureSpec.fit` learns statistics only from training entities; known-anomalous training entities are excluded from normal reference statistics according to `known_by_cutoff`. No labels reach `FeatureSpec`. Events after `as_of` are filtered in SQL. Validation/test features do not cap event time to training boundary.
5. Select nonconstant, low-redundancy columns using training rows only. `core.eda.select_training_features` uses deterministic variance + bounded correlation analysis; no labels, validation, or test. Reuse selected indices for validation/test/query.
6. Train per horizon + full model according to `core.train.model_plan`. LightGBM + isotonic calibration; choose validation threshold; build readable depth-3 tree. LLM template descriptions are optional.
7. Save drift reference from training windows. Save profile, templates, specs, selected features, models, calibrators, trees, metrics, `feature_stats`, `feature_selection`, `drift_reference`, manifest + hashes. `metrics_test` scores test once after freezing. Nothing below manifest creation may alter frozen artifacts; `metrics_test` is the explicit post-freeze test output created once.
8. Analysis loads matching bundle, never trains. Scoring uses full or horizon `FeatureSpec`; calibrated risk thresholds `High`/`Medium`/`Low`; feature contributions + tree path. Point-in-time `now` caps visible events. Batch drift checks unseen share + template-mix divergence; no automatic retraining.

### Feature families

- `count:<template>`, `first_s:<template>`
- `n_events`, `duration_s`, `last_event_s`, `max_gap_s`, `mean_gap_s`
- out-of-range counts/gaps/event totals learned from normal training
- `oor_*`
- first-order Markov transition surprise `markov_*`, including unseen/end when configured
- nearest-normal count-vector `nn_*`, excluding workload templates when supported
- workload clipping + template novelty handling

## Separate EDA operation

`EDAAgent` gives descriptive statistics over canonical event tables: numeric `describe`, modes, correlations, categorical profiles, missingness. It reads no labels + rereads no raw log. Its samples and reports are bounded. It runs separately from onboarding; onboarding uses `training_feature_recommendations` after candidate feature construction.

## Query + explanation

`core.query.run_query` returns dataset + fingerprint + selected/missing IDs + models + summary + per-entity evidence + correlation + drift + recommendation + optional LLM usage. `print_result`, JSON CLI output, web API output, citations, fallbacks, ordering, limits, and numeric probabilities come from existing code; explanation cannot override scores.

Correlation uses nearby entity starts + shared uncommon templates + pairwise timing; outputs are investigation leads, not root-cause proof. Recommendation uses calibrated score + feature evidence + correlation + drift; LLM suggestion remains cautious + evidence-linked + reversible. No action is executed.

## Failures

- invalid profile / raw path / regex / timestamps / insufficient lines / label source: stop with clear error.
- parse-rate or minimum-positive checks: stop before feature/model creation.
- no matching bundle or canonical tables: `BundleMissing` / `FileNotFoundError`; onboard explicitly.
- no entities: return empty query result when profile + bundle + canonical tables match.
- unknown entity ids: `missing_ids`, no score invented.
- unknown model: list available models.
- LLM disabled / provider failure / invalid output / bad citations: retain numeric output + tree/rules fallback.
- contract/LLM failure: no silent output claiming success.

## Job logs

App jobs record progress + tool outputs + errors. Persistent JSON lines are `.cache/job_logs/<id>.jsonl`; in-memory `JOBS` is process-local. Logs may contain dataset-derived content; credentials are not intentionally written. No background training occurs from query.
