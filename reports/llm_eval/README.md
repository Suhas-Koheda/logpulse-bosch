# LLM explanations: one working pass (HDFS_v1)

The full 30-entity evaluation was skipped after a change of plan. The numbers below come from `traces/llm_calls.jsonl`; the raw figures are in `usage.json`.

**Demo command:**

```
logpulse query profiles/hdfs_v1.json --from "2008-11-11 05:00:00" --to "2008-11-11 05:10:00" --limit 10
```

- **LLM on** (`demo_query_llm_on.txt`): 10 of 10 entities explained by the LLM. Every cited event id was checked against the entity's events, and the model's probability and risk were left unchanged.
- **LLM off** (`--no-llm` or `LLM_PROVIDER=none`, in `demo_query_llm_off.txt`): every entity still gets the templated reason and its tree branch.
- **Repeating the same query** gives 10 of 10 cache hits; the whole query takes 10 s.

**Totals across all calls:**

| Purpose | Calls | Valid on first pass | Median latency | 95th-pct latency | Tokens per call |
|---|---|---|---|---|---|
| Explanations | 40 | 95% | 10.6 s | 40.8 s | ~1,600 |
| Template descriptions | 27 | 96% | 10.2 s | 17.1 s | ~1,700 |

Total cost so far is about USD 0.03 (gpt-oss-120b on Groq, at the assumed list price).

**Template descriptions** for the frozen HDFS bundle are in `data/canonical/hdfs_v1/template_descriptions.json`, keyed by template id and text. They are generated with each template's share of training-period events as context, so frequent templates such as the read exception are described as routine.
