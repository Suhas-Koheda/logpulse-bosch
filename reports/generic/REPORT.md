# Generic anomaly detector: report (first complete pass)

Produced from the frozen bundles. Test data was scored once, after each bundle was frozen. The numbers are a first pass; optimizations are listed in [`docs/engineering/optimization-backlog.md`](../../docs/engineering/optimization-backlog.md).

## hdfs_v1 (bundle `bundles/hdfs_v1/7220149da8ec2ee9`, session mode, entity = block)

| model | meaning | val P | val R | val F1 | val PR-AUC | test P | test R | test F1 | test PR-AUC | val-period F1 (min–max over 3 periods) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| h5 | features from the first 5 s of the entity; target = final label | 0.713 | 0.268 | 0.389 | 0.272 | 0.724 | 0.366 | 0.486 | 0.358 | 0.3566–0.5304 |
| h60 | features from the first 60 s of the entity; target = final label | 0.983 | 0.384 | 0.553 | 0.426 | 0.972 | 0.477 | 0.639 | 0.511 | 0.5024–0.7169 |
| h600 | features from the first 600 s of the entity; target = final label | 0.929 | 0.539 | 0.682 | 0.544 | 0.928 | 0.601 | 0.730 | 0.604 | 0.6449–0.7337 |
| full | features from the whole entity (detection) | 0.977 | 0.994 | 0.985 | 0.989 | 0.807 | 0.987 | 0.888 | 0.807 | 0.978–0.999 |

Day 1 baseline on the same split (block level):

| Day 1 detector | val F1 | test F1 |
|---|---:|---:|
| rules agent (lifecycle OR novelty) | 0.941 | 0.861 |
| RandomForest (supervised upper bound) | 0.989 | 0.883 |

The generic full-trace model matches the Day 1 supervised upper bound without any HDFS-specific code.

## bgl (bundle `bundles/bgl/ddaff48091e76d2a`, window mode, entity = node-hour)

| model | meaning | val P | val R | val F1 | val PR-AUC | test P | test R | test F1 | test PR-AUC | val-period F1 (min–max over 3 periods) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| h3600 | features from the window; target = labelled line 300-3600 s after it | 0.120 | 0.916 | 0.212 | 0.115 | 0.021 | 0.865 | 0.041 | 0.021 | 0.0009–0.3072 |
| h21600 | features from the window; target = labelled line 300-21600 s after it | 0.153 | 0.880 | 0.261 | 0.157 | 0.065 | 0.855 | 0.122 | 0.065 | 0.0552–0.4801 |
| full | features from the window; target = labelled line inside the window (detection) | 0.984 | 0.422 | 0.591 | 0.622 | 0.764 | 0.215 | 0.336 | 0.288 | 0.3762–0.9625 |

Window mode: lead margin 300 s. A horizon model's target is a labelled line in (window end + lead margin, window end + horizon].

## bgl_nonalert (bundle `bundles/bgl_nonalert/df7470344f3bfc31`, window mode, entity = node-hour)

| model | meaning | val P | val R | val F1 | val PR-AUC | test P | test R | test F1 | test PR-AUC | val-period F1 (min–max over 3 periods) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| h3600 | features from the window; target = labelled line 300-3600 s after it | 0.048 | 0.968 | 0.090 | 0.046 | 0.071 | 0.185 | 0.103 | 0.029 | 0.0005–0.2251 |
| h21600 | features from the window; target = labelled line 300-21600 s after it | 0.062 | 0.854 | 0.115 | 0.060 | 0.080 | 0.186 | 0.112 | 0.059 | 0.0778–0.1505 |
| full | features from the window; target = labelled line inside the window (detection) | 0.995 | 0.573 | 0.727 | 0.631 | 0.019 | 0.044 | 0.027 | 0.132 | 0.1232–0.9833 |

Window mode: lead margin 300 s. A horizon model's target is a labelled line in (window end + lead margin, window end + horizon]. Features see non-alert lines only.

## Known weaknesses of this pass (details in the [optimization backlog](../../docs/engineering/optimization-backlog.md))

- **BGL vocabulary drift.** 73% of test entities contain templates unseen in training. Treating them as neutral (`feature_version` 3) stopped a false-positive collapse, but recall is still poor. Fixes: approximate template matching, mining templates on more data.
- **BGL prediction models are weak.** They lack node-history and cluster-context features.
- **HDFS test-period label drift** (re-replication) lowers test precision.
- **Calibration pushes probabilities to 0 and 1,** so the Medium risk level is rarely used.

## LLM usage (Groq, `openai/gpt-oss-120b`)

- Calls: 113; cache hits: 21 (hit rate 0.19); prompt tokens: 121,322; completion tokens: 36,021; errors: 6.
- By purpose: template_descriptions: 40 calls, 69,132 tokens; connectivity_check: 1 calls, 374 tokens; profile_draft: 8 calls, 15,394 tokens; profile_draft_revision: 2 calls, 8,630 tokens; explanation: 62 calls, 63,813 tokens

Explanation quality figures are in `reports/llm_eval/`; profile-drafting results are in `reports/profile_drafts/`.
