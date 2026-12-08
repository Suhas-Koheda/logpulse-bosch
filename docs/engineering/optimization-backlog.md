# LogPulse: optimization backlog

A working first pass comes first; these items come after it. Each entry says what is wrong or missing now, why it matters, and a likely fix. Every item was observed in this project, not guessed.

**Legend:**
- **P1:** hurts results or the demo.
- **P2:** clear improvement.
- **P3:** nice to have.

The source tag in brackets says where it was found.

## A. Parsing and templates (step 1)

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| A1 | P2 | The "any token with a digit" mask is aggressive. | It hides real words that contain digits (`ext3`, `x86_64`), which could merge distinct events. | Keep digit tokens that also appear in a dictionary or in many templates; let profiles override. |
| A2 | P2 | Variables without digits survive masking (hostnames, user and job names). | They split one event type into several keys. | Per-template variable detection: Drain3 wildcards, or token-position entropy across keys. |
| A3 | P3 | Variable-length lists make separate templates. | `to <IP>` vs `to <IP>, <IP>`: HDFS has 44 templates where loghub has 29. | Collapse repeated placeholder runs into one `<LIST>`. |
| A4 | P3 | Placeholder names can mislead. | `/10.x.x.x:port` is caught by the `<PATH>` pattern first. | Order IP before PATH, or match IPs inside paths. |
| A5 | P2 | Drain3's similarity threshold of 0.9 is a heuristic. | At 0.4 it merged "terminating" with "Interrupted". | Sweep per dataset on train: template count against anomaly-only template purity. |
| A6 | P2 | Template ids aren't stable across re-onboarding. | Cluster ids depend on feed order and data. | Key templates by a hash of their text; keep a mapping table across bundles. |
| A7 | P2 | `params` (masked values) are stored but unused. | Durations ("Took 19.73 seconds"), sizes and counts are real numeric signals; OpenStack's whole signal is timing. | Numeric parameter features per template slot (min/max/z-score against normal). |
| A8 | P2 | Only single-file sources are supported. | Hadoop has about 980 container files. | Accept a glob or folder in profiles; record the file of origin in `event_id`. |
| A9 | P3 | Syslog timestamps without a year. | Linux and Mac formats. | A profile-level `year` default, inferred from file metadata. [step 7] |
| A10 | P3 | The events contract gained a `seq` column. | Needed to order events within the same second. | Document it in the contract, or derive it from `event_id`. |
| A11 | P3 | Day 1's HDFS-specific parser (`logpulse/pipeline`) duplicates the generic parser. | Two code paths. | Retire it once the checkpoint page reads from generic tables. |

## B. Features (step 2)

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| B1 | P1 | Templates unseen in training (`__unseen__`) break BGL. | Drain3 `match()` only accepts exact template matches, and templates are mined on train only, so 73% of BGL test entities contain unseen events. 98.7% of the 204,085 old test false positives had unseen events; 132,747 fell on 2005-12-01 (the diagnostic dump). The quick fix (unseen neutral in Markov / nearest-normal / out-of-range, `feature_version` 3) drops BGL full-model validation F1 from 0.976 to 0.591; test F1 is 0.336, or 0.722 on known vocabulary. | Approximate template matching at inference; mine templates on train plus validation (`template_mining_fraction` 0.7 gave validation about 0.73); a separate "novel vocabulary" risk level in the query output; drift-triggered re-onboarding. |
| B2 | P1 | The workload-template rule (dispersion > 1 and present in at least 0.5% of normal entities) is a single threshold. | It fixed HDFS validation (full-model F1 0.264 → 0.985), but delete templates are also treated as workload. | Validate on more datasets; consider time-detrended dispersion; make the threshold a profile option. |
| B3 | P2 | No entity-history or persistence features. | The cross-dataset study shows "bad machines stay bad" (P(hot next \| hot) 0.758 vs 0.0006 in HDFS) and persistence AUC 0.69–0.95. | Per-entity-key rolling anomaly rate, using known-by-cut-off labels only. |
| B4 | P2 | No cluster-context features. | Bursts, recent volume, a dominant-template-spike flag: anomalies cluster 146–3,742× over random. | Window aggregates joined by time. |
| B5 | P2 | No severity features. | Day 1 rule: never as a symptom. But BGL depends on severity × template (PR-AUC 0.964 → 0.464 without it). | A team decision: allow severity as a *learned* feature, never as a rule. |
| B6 | P2 | The Markov chain is first order only. | Misses longer-range order effects. | Second-order or n-gram features, or a small sequence model (DeepLog-style) as a feature. |
| B7 | P2 | Window mode uses a fixed 1-hour window. | BGL failures happen at minute scale. | Several window sizes, sliding windows, or per-key sessionisation by inactivity gaps. |
| B8 | P2 | The nearest-normal search is approximate. | A cosine shortlist (top 8) over at most 2,000 reference vectors; unique-row hashing has a tiny collision risk. | An exact search for small vocabularies, an ANN index for large ones, and 128-bit hashing. |
| B9 | P3 | `first_s` features only for the top 60 templates. | Rare templates' timing is lost. | Add a per-family "first symptom time" aggregate. |
| B10 | P2 | Features are rebuilt per horizon and per query from `entity_events.parquet`. | Queries take about 7 s; HDFS onboarding about 2 min. | Cache per-entity prefix aggregates; incremental computation; DuckDB indexes. |
| B11 | P3 | `entity_events.parquet` is a derived cache that isn't listed in the contract. | Hidden dependency. | Make it an explicit derived table with its own version. |

## C. Training and evaluation (step 3)

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| C1 | P1 | Validation does three jobs at once: early stopping, isotonic calibration and threshold choice. | Validation metrics are optimistic. | Split validation into fit-selection and calibration halves, or use cross-fitting. |
| C2 | P1 | Calibrated probabilities pile up near 0 and 1, so the "Medium" risk level almost never appears. | 0–2 Medium entities per model. | Sigmoid or beta calibration, or risk levels from an alert budget or from precision targets. |
| C3 | P1 | Training data shifts later in the log. | HDFS re-replicated blocks are 91–94% anomalous before the test period and 50% within it, plus a new shape (1,122 blocks, always normal), which causes most test false positives. | Rolling retraining, a drift-aware evaluation, and per-incident metrics. |
| C4 | P2 | The training window is small: the first 19% of HDFS blocks. | Few training examples of later behaviour. | Rolling-origin evaluation across several cut-offs (the brief wants a spread over 3 periods). |
| C5 | P2 | Known-by-cut-off labels unrevealed anomalies as normal. | Consistent only because training features are also capped at the cut-off (fixed). The alternative might be cleaner. | Compare: drop unrevealed entities from training instead of labelling them normal. |
| C6 | P2 | Session horizon models (5 s, 60 s, 600 s) use the final label, including anomalies already revealed before the horizon. | That mixes detection with prediction. | Report "not yet revealed at T" separately; measure lead time against `reveal_ts`. |
| C7 | P2 | No alert-budget metric. | Day 1's plan: precision at the top 3% of entities. | Add precision@budget and per-incident recall to the metrics. |
| C8 | P2 | LightGBM hyperparameters are untouched defaults. | | A small search on the fit-selection split only. |
| C9 | P2 | Labels are rule-made (HDFS, BGL), so scores are partly circular. | BGL labels can be reproduced by template lookup (F1 0.9998). | Report the BGL non-alert variant; use incident-level and new-type recall. |
| C10 | P3 | Per-type recall isn't reported in the generic metrics. | It exists in Day 1. | Join anomaly types in evaluation only. |
| C11 | P3 | No incident grouping. | 16,838 anomalous blocks vs far fewer real incidents (Day 2 plan). | Group by time and pattern; count incidents. |
| C12 | P1 | BGL prediction models (next 1 h / 6 h) are weak. | Test F1 0.041 / 0.122; the non-alert full model gets validation 0.727 but test 0.027. | Node-history and recency features (B3), cluster context (B4), several window sizes (B7). |
| C13 | P2 | The F1-optimal threshold picked on validation is unstable under drift. | | Alert-budget thresholds (C7), or recalibrate per period. |

## D. Drift and the query path (steps 4 and 6)

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| D1 | P1 | A fixed JS-divergence threshold misfired on a normal 5-minute batch (0.26 > 0.2). | Short windows naturally differ from the long-run mix. | Done in code: learned per window size from training windows (`drift.reference`). Needs wiring into onboarding for every bundle. |
| D2 | P2 | The unseen-share threshold is a fixed 5%. | | Learn it from validation windows too. |
| D3 | P2 | There is no automatic re-onboarding; the template vocabulary is frozen. | That's by design (the brief), but BGL shows the vocabulary drifts. | An incremental template update plus a scheduled re-onboarding proposal. |
| D4 | P3 | Queries take about 7 s and reload feature specs each time. | | Keep a warm process or service, and cache loaded bundles. |

## E. LLM (step 5 and step 7)

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| E1 | P2 | The explanation-quality evaluation is minimal. | | The 30-entity evaluation: validity, citations, verdict agreement, latency, tokens; then the hard-case set (319 anomalies with normal-looking counts). |
| E2 | P2 | One model only (`openai/gpt-oss-120b` on Groq). | | Compare a smaller and a larger model; measure cost and latency against quality (the Day 2 evaluation suite). |
| E3 | P3 | A reasoning model's thinking counts against `max_tokens`. | Long explanations can be cut off. | A per-purpose token budget; retry with a higher budget. |
| E4 | P2 | Template descriptions for frozen bundles live in a side cache. | Bundles frozen before the key existed. | Re-onboard with the LLM on, so descriptions are written into the bundle. |
| E5 | P2 | No prompt-injection tests on real log text. | Log text is untrusted. | Adversarial fixtures (log lines that carry instructions) in tests. |
| E6 | P3 | No Claude provider yet. | The brief allows switching later. | Add a `claude` branch in `llm.py` (one module only). |
| E7 | P2 | Profile drafting (step 7) is tested on a few formats only. | | Add presets for JSON lines, syslog and ISO formats; run on every on-disk format; draft label sources with human approval. |
| E8 | P2 | Explanations sometimes name template ids ("T0001") or use the wrong verb ("read error" for a write exception). | Agent 2 found this in the live run. | Map ids to short names before sending; pass each template's phase as context; post-check the output. |
| E9 | P1 | Explanation latency: median 10.6 s, 95th percentile 40.8 s, called one entity at a time. | A query with 12 risky entities took 35 s. | Run explanations in parallel; one call per unique anomaly shape; low reasoning effort or a smaller model. |
| E10 | P2 | 5% of first attempts return invalid JSON or a missing citation. | It costs a second call. | A stricter schema (`cited_event_ids` minItems 1); a shorter prompt. |
| E11 | P2 | The nearest-normal contrast example is taken from the same query batch. | It varies with the batch. | Store one normal example per shape in the bundle at onboarding. |
| E12 | P3 | The lead model is picked by risk, then by how much of the entity it sees. | | Explain from all models together. |
| E13 | P3 | The cost estimate is based on an assumed list price. | | Check the Groq console; record the price per model in configuration. |
| E14 | P2 | New onboardings don't pass the template frequency to the description prompt. | That context helps the LLM judge "routine vs problem". | Pass `freq=spec.template_freq` to `describe_templates` in `onboard.py`. |
| E15 | P2 | Template descriptions stop partway when Groq rate-limits. | BGL 314/357, BGL non-alert 300/316 described. | More retries with backoff; fill the gaps later via `describe_to_cache`. |
| E16 | P1 | Ingest can't read year-less timestamps: year 1900 becomes a negative epoch and the line is rejected. | OpenSSH and Linux drafts parse in validation but can't onboard. The year (2023) was the LLM's guess. | Add `timestamp.default_year` plus year-rollover handling to `ingest._ts`; take the year from file metadata or ask a person. |
| E17 | P2 | Low entity-key coverage doesn't trigger a profile revision. | Zookeeper's drafted session key covers only 3% of lines. | Revise when coverage is below about 50%, or prefer window mode on a field. |
| E18 | P2 | All agents and runs share one Groq key and its rate limit. | 3 of 9 drafting calls were rate-limited; the request had to shrink to 40 lines × 160 characters. | A shared token-per-minute limiter in `llm.py`; separate keys per environment. |
| E19 | P2 | Multi-line stack traces always fail the line regex. | | Fold continuation lines into the previous event before parsing (a profile option). |
| E20 | P3 | No label drafting: label sources are always left as TODO. | That's by design (labels are a human decision), but it slows onboarding. | Detect candidate label files and columns and propose them for approval. |
| E21 | P3 | Drafted split cut-offs and horizons are defaults. | | Derive them from the time span and the label positives per split. |
| E22 | P3 | `usage_summary()` reads the whole shared trace file. | Per-run cost mixes in other runs. | A run id in each trace line; summarize per run. |

## F. Engineering and packaging

| # | Pri | Item | Evidence / why | Likely fix |
|---|---|---|---|---|
| F1 | P1 | LightGBM is linked into the venv from the system site-packages with a symlink (nothing was downloaded). | Fragile, and not reproducible. | `pip install lightgbm` in Docker; add it to `pyproject.toml`. |
| F2 | P2 | ~~DuckDB's deprecated `fetch_arrow_table`~~ | | Done: replaced by `to_arrow_table` in `contract.py`. |
| F3 | P1 | No git repository and no CI. | Parallel agents and forked sessions edit the same tree. | `git init`, commit per step, run tests in CI. |
| F4 | P2 | No Docker image yet (Day 2 plan). | | A Dockerfile with data mounted, not baked in. |
| F5 | P2 | Acceptance tests use synthetic data only. | | Add real-data regression checks: row counts, template counts, metric bounds. |
| F6 | P3 | The dashboard is a static snapshot served by `python -m http.server`. | It must be regenerated by hand. | Regenerate on onboarding and query, or serve live. |
| F7 | P3 | The notebook generator script lives in a temp folder. | It can't be regenerated after a reboot. | Move it to `notebooks/build_walkthrough.py`. |
| F8 | P2 | BGL onboarding is memory-heavy (1.8M entities; about 7.7 GB seen in a related job). | | Sparse everywhere, chunked feature building, normal-entity subsampling. |
| F9 | P3 | The fingerprint now also includes the profile hash and `feature_version` (an extension beyond the brief). | Needed so stale bundles re-onboard. | Document it in the brief and report. |
| F11 | P2 | The console app is a single-process standard-library HTTP server with in-memory jobs. | | Fine for a demo. For real use: FastAPI or uvicorn, a job queue, auth, and persisted job logs. |
| F12 | P3 | A stale bundle (`bundles/hdfs_v1/4b48b832d04f9108`, from before `feature_version` 3) is still on disk. | | Garbage-collect bundles whose fingerprint isn't current. |
| F10 | P3 | Day 1 artifacts and the generic detector live side by side. | Two result sets, two pages. | One dashboard driven by bundles. |

## G. Findings to carry into the design

- **Severity is not a rule anywhere.** WARN precision is 0.06 on HDFS; all 4 OpenStack anomalies are INFO.
- **Prediction is local and short-range.** Write failures show within 5 s, and one slow node gave about 30–40 min of warning. Delete-time anomalies are not predictable at write time.
- **OpenStack can't be supervised** (4 labels). A no-label fallback (timing or novelty) is a future feature; it's out of scope by the brief.
