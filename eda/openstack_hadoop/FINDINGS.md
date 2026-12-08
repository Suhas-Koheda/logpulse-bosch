# OpenStack (loghub) - EDA findings for LogPulse

Scope: OpenStack only. Every number below was computed by the scripts in `scripts/` on the full raw files in `data/raw/OpenStack/`. Reproduce with (run from `eda/openstack_hadoop/`):

```
python3 -P scripts/parse_openstack.py /home/sinha/code/bosch/data/raw/OpenStack /home/sinha/code/bosch/data/loghub/OpenStack /home/sinha/code/bosch/data/processed/OpenStack.parquet
python3 -P scripts/eda_openstack.py   /home/sinha/code/bosch/data/processed/OpenStack.parquet figures
```

**Short version.** The data is a lab loop on one compute host: create a VM, wait for it to boot, delete it, repeat every ~42 s. That gives about 24 h of active workload (29.5 h of logs). The "anomalies" are only **4 VMs that booted slowly**. They produce **no errors or warnings, and no unusual event sequence**. They show up only as **timing**: a longer "Creating image -> VM Started" phase in nova-compute. That slowdown has visible knock-on effects in another service (nova-api gets more client polling). The "normal" files also contain an **unlabeled real incident**: an identity-service failure at 06:25 that stopped the whole workload. The data is very good for latency- and silence-based detection and for cross-service tracing. It is weak for "predict before failure" and has almost no labels.

---

## 0. Log vocabulary in 60 seconds

| Term | Meaning here |
|---|---|
| **log line / event** | One timestamped message written by a program. |
| **service** | Which OpenStack program wrote it: `nova-api` (the REST front door), `nova-compute` (the agent on the hypervisor host that actually builds VMs), `nova-scheduler` (picks a host). |
| **component / logger** | The Python module inside the service, e.g. `nova.compute.claims`. |
| **level** | Severity chosen by the developer: INFO < WARNING < ERROR < CRITICAL. Severity is *not* the same as "something is wrong" (see section 8). |
| **template** | The fixed text of a message with variable parts masked, e.g. `[instance: <*>] Took <*> seconds to spawn the instance`. Thousands of lines collapse into ~100 templates. |
| **request id (`req-...`)** | A UUID that OpenStack attaches to everything done on behalf of one API call. It is the main **correlation key** across services. |
| **instance id** | The UUID of a VM. The second correlation key, and the unit that the labels use. |

---

## 1. Format: one raw line, field by field

```
nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
```

| # | Field | Example | Meaning |
|---|---|---|---|
| 1 | Log record (source file) | `nova-api.log.1.2017-05-16_13:53:08` | Which service log the line came from. The prefix before `.log` is the **service**. A change from `.log.1` to `.log` marks a **log rotation** (this matters in section 6, case B). |
| 2-3 | Date, time | `2017-05-16 00:00:00.008` | Millisecond resolution. Local time. The hourly usage audit is logged 6 h ahead of the period it covers, so the clock is UTC-6. |
| 4 | PID | `25746` | Process id. nova-api has 22 worker PIDs. nova-compute and nova-scheduler have 1 each. |
| 5 | Level | `INFO` | INFO 204,506 / WARNING 3,118 / ERROR 194 / CRITICAL 2 lines. |
| 6 | Component | `nova.osapi_compute.wsgi.server` | Python logger name. |
| 7 | Request context `[...]` | `[req-<uuid> <user> <tenant> - - -]` | `req-` id + user id + project id (+3 unused domain fields). `[req-... - - - - -]` = a periodic/system task. `[-]` = no context. |
| 8 | Content | `10.11.10.1 "GET ..." status: 200 len: 1893 time: 0.2477829` | Free text. For API access lines it holds the client IP, HTTP method and path, **status code**, **response size in bytes (`len`)** and **response time in seconds (`time`)**. |

Other content families: `[instance: <uuid>] Took 19.73 seconds to spawn the instance on the hypervisor.` (nova-compute timings), claims (`Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1 CPU`), the resource tracker (`Final resource view: ... used_ram=2560MB ... used_vcpus=1`), and Python tracebacks (one ERROR line per traceback line).

Parsing: one regex handles 207,820/207,820 lines (the context bracket and the content are optional). Output: `data/processed/OpenStack.parquet` (207,820 rows x 36 columns). It holds `split, service, ts, level, component, req_id, user_id, tenant_id, instance_id, template_id, template, loghub_event_id, http_method, http_path, http_status, resp_len, resp_time_s, took_s/took_what, claim_*, host_used_*, sync_*, is_anomalous_instance`. 27.8% of lines carry an instance id and 92.5% carry a request id.

The loghub 2k sample (`data/loghub/OpenStack/OpenStack_2k.log`) is the first 2,000 lines of `openstack_normal1.log`: about 15 minutes, 1,969 INFO + 31 WARNING, no ERROR and no labeled VM. Use it only to learn the format, never for anomaly work.

---

## 2. Scale, time span, services, levels

| File (split) | Lines | Span | Lines/min | nova-api | nova-compute | nova-scheduler | WARNING | ERROR | CRITICAL |
|---|---|---|---|---|---|---|---|---|---|
| normal1 | 52,312 | 2017-05-16 00:00 -> 06:25 (6.42 h) | 136 | 27,739 | 24,384 | 189 | 855 | 25 | 1 |
| normal2 | 137,074 | 2017-05-16 15:15 -> 05-17 12:02 (20.78 h) | 110 | 65,321 | 71,143 | 610 | 1,988 | 169 | 1 |
| abnormal | 18,434 | 2017-05-14 19:39 -> 21:56 (2.29 h) | 134 | 9,808 | 8,559 | 67 | 275 | **0** | **0** |

- **One compute host only** (`cp-1.slowvm1.tcloud-pg0.utah.cloudlab.us`) and three nova services. Keystone (identity), Neutron (network), Glance (images) and libvirt do not have their own logs. They appear only indirectly, as clients or error messages inside nova logs.
- **The workload is a synthetic loop with one VM alive at a time.** A new `POST /servers` arrives every 41.8 s (median, all splits). A healthy VM goes: POST -> claim on compute 0.3 s later -> "Creating image" -> VM Started ~13 s later -> network plugged ~6.6 s later -> spawned (~19.8 s in total) -> ~7.5 s idle -> DELETE -> destroyed in ~1 s -> "VM Stopped" ~15.3 s after the DELETE. A client polls `GET /servers/detail` all the time (median gap 1.2 s), and booting guests call the metadata API.
- The abnormal file is dated **two days before** the normal files. All files are time-ordered.
- Volume is flat while the workload runs (Fig. 1). In normal2 it collapses at 05-17 06:25 (section 6, case B).
- **Errors are rare and come from only two sources** (all in normal files): 8 image-cache tracebacks in nova-compute (8 x 24 lines = 192 ERROR lines) and 2 identity failures in nova-api (each 1 ERROR + 1 WARNING + 1 CRITICAL line). If you collapse multi-line tracebacks, **196 ERROR/CRITICAL lines become 12 events**. Count events, not lines.
- WARNINGs are almost all one benign periodic message, `Unknown base file: /var/lib/nova/instances/_base/...`: 3,059 of 3,118, all from nova-compute. The median is about 116-135 WARNING lines per hour in every split, so WARNING volume carries no signal.

| Level per hour | nova-api | nova-compute |
|---|---|---|
| normal1 WARNING / ERROR / CRITICAL | 0.16 / 0.16 / 0.16 | 133.1 / 3.74 / 0 |
| normal2 WARNING / ERROR / CRITICAL | 0.05 / 0.05 / 0.05 | 95.6 / 8.09 / 0 (diluted by 5.6 idle h) |
| abnormal WARNING / ERROR / CRITICAL | 0 / 0 / 0 | 120.1 / 0 / 0 |

![Fig 1](figures/os_volume_by_service.png)
*Fig. 1 - Lines per 5 min per service. Dashed: minutes with ERROR/CRITICAL lines (normal files only). Orange bands: the 4 labeled VMs, which produce no visible volume change.*

---

## 3. Templates: head vs long tail

- **99 distinct templates** after regex masking (UUIDs, request ids, hex ids, IPs, paths and numbers replaced by placeholders). The 43 templates loghub derived from the 2k sample match **99.90%** of all 207,820 lines.
- Very top-heavy. The API access line alone is 33.6% of all lines. The top 5 templates cover 57.4%, the top 10 cover 66.3%, the top 20 cover 76.2% and the top 30 cover 86.2%. 35 templates have 10 lines or fewer, and most of those are traceback lines and rare metadata URLs.
- The abnormal file uses 68 templates and **contains no template that is absent from the normal files**. Methods that look for "new" or "rare" templates have nothing to find here.

---

## 4. Labels: what is marked and what the anomalies look like

`anomaly_labels.txt` lists **4 VM instance UUIDs** ("VM instances have injected anomalies as observed in openstack_abnormal.log"). The file says nothing about what was injected, and we could not check the original papers offline. So the labels are **per VM (per instance)**: no timestamps, no root cause, no per-line flags.

| | Value |
|---|---|
| VMs in abnormal file | 198 (195 with a complete lifecycle) |
| Labeled VMs | 4, i.e. **2.0%** of VMs in the abnormal file and 0.19% of all 2,069 VMs |
| Lines belonging to labeled VMs | 112 (28 each) = **0.61%** of the abnormal file |
| Levels of those lines | 112 INFO. **Zero WARNING/ERROR.** |
| Unlabeled VMs in the abnormal file | 194. Treat them as normal, with care (see VM d7d68893 below) |

**How the injected anomaly shows up: a slow boot, nothing else.** Per-VM phase timings from the compute log:

| Phase / metric (seconds) | normal VMs (n=1,869), median [max] | abnormal-file unlabeled (n=193), median [max] | **labeled (n=4), values** |
|---|---|---|---|
| `Took X seconds to spawn` | 19.74 [22.56] | 19.76 [26.69] | **41.81, 29.46, 50.72, 31.27** |
| `Took X seconds to build` | 20.54 [23.34] | 20.61 [27.61] | **42.81, 30.32, 51.59, 32.12** |
| Creating image -> VM Started | 13.08 [15.30] | 13.07 [19.81] | **34.65, 22.44, 44.45, 25.22** |
| claim -> Creating image | 0.63 [1.07] | 0.63 [0.92] | 0.71-0.82 (normal) |
| VM Started -> network-vif-plugged | 6.62 [8.14] | 6.67 [7.76] | 6.0-7.1 (normal) |
| destroy / deallocate network | 1.02 / 0.47 | 1.01 / 0.47 | 1.00-1.03 / 0.44-0.62 (normal) |
| API response times for this VM: POST / GET / DELETE (median) | 0.50 / 0.20 / 0.26 | same | within normal range (DELETE 0.24-0.45 s vs normal max 1.25 s) |

So all the extra time sits in **one phase on nova-compute, between "Creating image" and "VM Started"** (disk image creation plus domain launch). Every other phase, the network wait, the teardown and the API calls are normal (Fig. 2, Fig. 4).

The **event sequence is also normal.** All 4 labeled VMs have exactly the most common normal sequence of 28 events, which 1,561 of 1,872 normal VMs share. No VM in the abnormal file contains an event transition (bigram) that never occurs in normal data, so a sequence-only detector scores AUC = 0.50 (chance). **DeepLog-style "next log key" models cannot find these anomalies from the templates alone.** They need the timing and parameter values.

**Probable label noise.** VM `d7d68893` (unlabeled, created 21:44:37, between two labeled VMs) took 26.69 s to spawn, more than any of the 1,869 normal VMs. It is flagged by every timing signal below. Treat it as a borderline or unlabeled anomaly when scoring.

The anomalies come in **two bursts**: 21:07-21:09 (2 labeled VMs back to back) and 21:42-21:47 (2 labeled + d7d68893). That is effectively **2 incidents**, not 4.

Example anomalous lines (normal text, abnormal duration):
```
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:07:37.924 2931 INFO nova.virt.libvirt.driver [req-d6143bd4-... 113d3a99... 54fadb41... - - -] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Creating image
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:08:12.571 2931 INFO nova.compute.manager [req-3ea4052c-... - - - - -] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] VM Started (Lifecycle Event)
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:08:19.736 2931 INFO nova.compute.manager [req-d6143bd4-...] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Took 41.81 seconds to spawn the instance on the hypervisor.
```
(The normal pattern is "Creating image" -> "VM Started" in about 13 s and a spawn time of about 20 s.)

![Fig 2](figures/os_spawn_time_anomalies.png)
*Fig. 2 - Spawn time of every VM. The 4 labeled VMs (orange) are the only clear outliers. The one blue point near 27 s in the abnormal file is d7d68893.*

---

## 5. Correlation keys and a cross-service timeline

| Key | Where | What it links |
|---|---|---|
| `req-<uuid>` (user request) | api + compute | `POST /servers` (api) -> claim, Creating image, spawn, build (compute). `DELETE` (api) -> Terminating, destroy, delete files (compute). 4,129 request ids appear in both services, which is exactly 2,065 POSTs + 2,064 DELETEs. |
| `instance <uuid>` | api + compute | `GET /servers/<uuid>`, `DELETE /servers/<uuid>`, Neutron's `network-vif-plugged ... for instance <uuid>` event (api), and every `[instance: <uuid>]` compute line |
| `req-<uuid>` (system) | one service | Long-lived periodic contexts, e.g. `req-3ea4052c` = compute lifecycle-event handler for all VMs, `req-addc1839` = compute periodic tasks. **Do not use these to link VMs.** |
| host name | compute + scheduler | Only one host, so this is not useful |
| time | all | One VM at a time, so time windows are unambiguous |

**Where is nova-scheduler? It is not in the request path in these logs.** Its 866 lines are a periodic job every ~122 s with 2 templates ("Successfully synced instances from host" / "The instance sync ... did not match. Re-created its InstanceList"). They have no instance ids and no request id shared with api or compute. The scheduling decision happens between the API and the compute claim, but nothing is logged at INFO level. **An api -> scheduler -> compute trace is therefore not possible.** The trace is api -> compute via the request id. The hop takes 0.30 s median (POST logged -> claim logged, p99 0.44 s).

**Example timeline: labeled VM 1643649d, every line linked by instance id or user request id (30 lines, 2 services, 5 request ids).** See Fig. 4 for the same thing as a swimlane next to a normal VM.

| t (s) | Time | Service | req | Event |
|---|---|---|---|---|
| 0.000 | 21:46:48.301 | nova-api | req-1f32a51e | `POST /v2/<tenant>/servers` -> 202, time 0.54 s |
| 0.321 | 21:46:48.622 | nova-compute | req-1f32a51e | `Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1 CPU` (+6 claim lines) |
| 0.557 | 21:46:48.858 | nova-api | req-d756f36f | `GET /servers/1643649d...` -> 200 |
| 1.027 | 21:46:49.328 | nova-compute | req-1f32a51e | `Creating image` |
| | | | | *(nova-compute writes nothing at all for 14.7 s; nova-api keeps serving polls)* |
| 26.244 | 21:47:14.545 | nova-compute | req-3ea4052c (system) | `VM Started` -> `VM Paused` (normal is about 13 s after Creating image, here 25.2 s) |
| 32.266 | 21:47:20.567 | nova-api | req-2cf27714 (Neutron's service user) | `Creating event network-vif-plugged:... for instance 1643649d...` + `POST os-server-external-events` -> 200 |
| 32.291 | 21:47:20.592 | nova-compute | - | `Instance spawned successfully.` |
| 32.292 | 21:47:20.593 | nova-compute | req-1f32a51e | `Took 31.27 seconds to spawn the instance on the hypervisor.` |
| 32.425 | 21:47:20.726 | nova-compute | req-1f32a51e | `Took 32.12 seconds to build instance.` |
| 39.475 | 21:47:27.776 | nova-api | req-a5e83dff | `DELETE /servers/1643649d...` -> 204 |
| 39.512 | 21:47:27.813 | nova-compute | req-a5e83dff | `Terminating instance` -> destroyed -> files deleted -> `Took 1.02 seconds to destroy` |
| 54.727 | 21:47:43.028 | nova-compute | - | `VM Stopped (Lifecycle Event)` |

![Fig 4](figures/os_instance_timeline.png)
*Fig. 4 - Swimlanes for a labeled VM vs a typical normal VM. Only the thick bar (Creating image -> VM Started) differs: 25.2 s vs 13.0 s.*

---

## 6. "Root cause in one service, symptoms in another": three real cases

**Case A - labeled slow boots: the cause is in nova-compute, the symptom shows in nova-api traffic, not latency** (Fig. 5)

| Signal | Service | Normal | Labeled VMs | Useful? |
|---|---|---|---|---|
| Creating image -> VM Started | compute | median 13.1 s, max 15.3 s | 22.4-44.5 s | **Root-cause location** |
| Longest silence between compute lines | compute | median 0.11 s, max 13.85 s over 29 h | 14.7-31.2 s | **Yes.** All 6 silences above the normal max in the abnormal file fall inside the image phase of a labeled VM (5) or d7d68893 (1). nova-api kept logging 18-40 lines during each silence, so the host was up and only compute had gone quiet. |
| Client polls `GET /servers/detail` per VM (POST -> build done) | api | median 27, max 30 | **40, 42, 56, 68** | **Yes.** This is the downstream symptom: the client keeps asking "is it ready?". Correlation with spawn time is r = 0.954. |
| POST -> DELETE time per VM | api | median 28.7 s, max 31.8 s | 37.9-59.8 s | yes (same effect) |
| API response time (`time:`) | api | servers/detail median 264.6 ms | 262.9 ms during labeled lifecycles (p95 331 ms vs 365 ms elsewhere) | **No.** Users see a slower VM, not a slower API. |
| POST -> compute claim hop | api -> compute | median 0.303 s | 0.321, 0.330, 0.509, 0.562 s (81st-99.8th pct of normal) | weak, n=4 |

Plain-language reading: a dashboard of API latency would show nothing. The compute agent's own timings, and its unusual silence, point to the faulty stage. The API layer shows the *consequence* (more polling, a longer end-to-end wait). This is the "symptoms elsewhere, root cause here" pattern, small but real.

![Fig 5](figures/os_cross_service_symptoms.png)
*Fig. 5 - The whole abnormal file. From top: spawn time per VM (compute), compute log silence, client polls per VM (api), per-minute p95 API latency (api). Dashed lines = maximum seen in normal runs. The last panel stays flat.*

**Case B - 06:25 identity failure (UNLABELED, in the "normal" files): the cause is outside nova (Keystone), the symptom is in nova-api, the consequence is in nova-compute** (Fig. 6)

```
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.044 25749 ERROR keystonemiddleware.auth_token [...] Bad response code while validating token: 503
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.045 25749 WARNING keystonemiddleware.auth_token [...] Identity response: <!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.046 25749 CRITICAL keystonemiddleware.auth_token [...] Unable to validate token: Failed to fetch token data from identity server
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.049 25749 INFO nova.osapi_compute.wsgi.server [...] "GET /v2/.../servers/detail HTTP/1.1" status: 503 len: 323 time: 0.0101860
```
- The same event happens at **06:25 on both days**: normal1 ends on its 503 at 06:25:02.870, and normal2 has it at 06:25:03.049. **Log files rotate at that same moment** (`nova-api.log.1...` ends 06:25:03.049 and `nova-api.log...` starts 06:25:06.592; compute 06:25:00 -> 06:25:05; scheduler 06:23:26 -> 06:25:31). 06:25 is the default time of Ubuntu's daily cron jobs, which include log rotation. Our *hypothesis* (not provable from these logs) is that daily log rotation restarted the identity web server for a few seconds.
- **The effect is a real outage of the workload.** The last `POST /servers` is at 06:24:44. `GET /servers/detail` drops from **2,822/hour** over the 6 h before to **1 call** in the 5.63 h after. After 06:25 nova-api writes only 101 lines, against 13,493 for nova-compute (periodic tasks only).
- **The symptom spreads to compute:** the last VM (`96c58299`, built at 06:25:06) is never deleted. All 332 resource-tracker samples afterwards report `used_ram=2560MB, used_vcpus=1`, i.e. a stranded VM.
- Right after the 503, the next calls are the **slowest of the whole dataset**: 4.16 s, 2.24 s, 2.24 s and 2.14 s between 06:25:06 and 06:25:17. That is 5-8x the normal p99 of their endpoints.
- Detecting it is easy (CRITICAL + 503 + volume collapse), but **it is not labeled**. Anyone training on "normal = clean" includes this outage as normal behaviour.

![Fig 6](figures/os_incident_0625.png)
*Fig. 6 - normal2, 05:25-07:25: nova-api volume goes to ~0 after the 503 (top), last-ever slow requests (middle), the host keeps 1 VM allocated for the rest of the file (bottom).*

**Case C - an ERROR in one compute component caused by an action in another** (normal noise, not a fault). All 8 ERROR tracebacks (`InvalidDiskInfo: ... qemu-img: Could not open '/var/lib/nova/instances/<uuid>/disk': No such file or directory`) come from the periodic image-cache task. Each one fires **17-46 ms after `Deletion of ... complete` for that same instance**. It is a race between the API's DELETE path and a background scan. It is harmless: the VM before and after behaves normally. A root-cause agent should explain it as "background task tripped over a VM being deleted", not as a disk fault.

---

## 7. Precursors: does anything rise before the failure?

| Question | Answer (computed) |
|---|---|
| WARNING/ERROR before the labeled VMs? | No. 63-68 WARNING lines in the 30 min before each labeled VM vs 53-63 per full 30-min bucket elsewhere in the file, all the same benign template. 0 ERROR in the whole abnormal file. |
| Spawn time trending up before? | No. The 3 VMs before each first-in-burst anomaly had normal spawn times (19.2-21.0 s and 18.9-19.9 s). Inside a burst, a slow VM is followed by another (41.81 -> 29.46 s, and 26.69 -> 31.27 s). With 2 bursts that is an anecdote, not a model. |
| API latency rising before? | No (Fig. 5, bottom). Per-minute p95 of `GET /servers/detail` in the abnormal file: median 0.341 s, max 0.414 s, the same as normal (0.347 / 0.415 and 0.343 / 0.471). |
| Before the 06:25 outage? | 5 latency spikes (>0.539 s) in the 30 min before, against 1.68 expected at the file-wide rate. But hours 01:00-04:59 of the same night had 5-7 spikes per hour, so this cannot be told apart from normal night-time noise. A sudden cron-triggered event would not be expected to have a precursor anyway. |
| **In-flight (early) detection?** | **Yes, and it is the best "predict" story here.** If no `VM Started` arrives within 15.3 s of `Creating image` (the normal max), raise an alert. The alert fires **26.7 s, 14.3 s, 35.6 s and 16.1 s** before the `Took .. to build` line for the 4 labeled VMs. The same rule tuned on normal1 alone gives **0 false alarms on 1,313 normal2 VMs**. The silence rule (compute quiet for >13.85 s) gives 0 false alarms in normal2 too. |

Takeaway for the "predict failures before they occur" scenario: this dataset supports **early detection of a slow operation while it is still running** (lead time of seconds). It does not support forecasting minutes or hours ahead. There is no gradual degradation to learn from.

---

## 8. Normal spikes vs real anomalies (examples to show the judge)

| Looks alarming | Count | Actually | How to tell |
|---|---|---|---|
| HTTP 404 on `POST /os-server-external-events` | 2,064 (exactly 1 per VM) | Normal: Neutron reports an event for a VM that was just deleted (`HTTP exception thrown: No instances found for any event`) | 1 per VM lifecycle, right after delete |
| HTTP 404 on metadata `GET .../user_data` | 1,905 | Normal: the guest asks for user-data and none was configured | Comes from guest IPs (10.11.x.x), on every boot |
| 8 ERROR tracebacks (192 lines) | 8 events | Benign race with VM deletion (Case C) | Within ~50 ms of the same instance's file deletion |
| `Unknown base file` WARNING | 3,059 | Periodic image-cache housekeeping | Constant rate, every split |
| `While synchronizing instance power states, found 1 instances in the database and 0 instances on the hypervisor` WARNING | 45 | VM being created or deleted during the sync | All "1 vs 0" |
| API latency spikes > 0.539 s (normal p99.9) | normal1 10 (1.56/h), normal2 51 (3.37/h), abnormal 1 (0.44/h) | Random tail noise, more at night. Not tied to the labels. No more likely to be near a DELETE or a metadata burst than a random call (4/61 vs 48/500). | Isolated single requests |
| servers/detail at 97 ms vs 265 ms | bimodal | Response size: 211 bytes (no VM in the list) vs ~1,892 bytes (1 VM). r(len, time) = 0.62 | Condition latency on `len` |
| **Slow VM boot (labeled)** | 4 (+1 borderline) | **Real anomaly** | Phase timing far beyond the normal max, compute silence, more polling |
| **06:25 identity 503 + workload stop** | 2 (unlabeled) | **Real incident** | CRITICAL + 503 + API volume collapse + stranded VM |

Statistical caution: with ~67k samples, the KS test calls `DELETE` (p = 3e-5) and `GET /servers/<uuid>` (p = 0.039) latencies "different" between the normal and abnormal files, yet the medians differ by only +4.2 ms and -2.1 ms. `GET /servers/detail` (D = 0.014, p = 0.18) and `POST /servers` (p = 0.38) are not different. The abnormal file's API latency is effectively the same as normal.

Per-endpoint API latency (medians; normal vs abnormal file): servers/detail 264.6 vs 264.5 ms (p95 ~0.365 s), POST /servers 503 vs 507 ms (p99 ~0.73-0.77 s), DELETE 261 vs 265 ms, GET /servers/<uuid> 196 vs 194 ms, os-server-external-events ~92 ms, metadata endpoints bimodal (~1 ms vs ~0.2-0.3 s).

![Fig 3](figures/os_api_latency.png)
*Fig. 3 - Left: response time per endpoint, normal vs abnormal file (log scale). Right: per-minute p95 in the abnormal file, with the labeled VMs shaded. Nothing stands out.*

---

## 9. Numeric signals: what exists and what does not

| Signal | Exists? | Notes |
|---|---|---|
| **Response time** | **Yes** | `time:` on every API access line (98,733 lines with an HTTP status). Real, per request, in seconds. |
| Response size, HTTP status | Yes | `len:` and `status:` (200: 90,633; 202: 2,065; 204: 2,064; 404: 3,969; 503: 2). len tracks how many VMs are listed. |
| **Operation durations** | **Yes (best signal)** | `Took X seconds to spawn/build/destroy/deallocate`, plus phase gaps derived from event timestamps |
| **CPU utilization** | **No** | There is no CPU usage metric anywhere. `vcpus` values are *allocations*: the claim is always 1, and the host total is 16. |
| **Memory utilization** | **No** | `used_ram` is *allocated* memory from the resource tracker (1,739 samples): always 512 MB (no VM) or 2,560 MB (one VM). The claim is always 2,048 MB. It is flat and does not show degradation. |
| Disk | Allocation only | used_disk 0 or 20 GB |
| Counters | Yes | instances in DB vs hypervisor (always 1 vs 0 when the warning fires), hourly "N instances" audit |

**"CPU/memory rising before degradation" cannot be demonstrated with this dataset.** "Response time" can, but in this data it does *not* rise before the labeled anomalies (the honest result). The right latency to watch is the **compute operation duration**, not the API `time:` field.

---

## 10. Cheap baselines (separability)

Evaluated on the 195 complete VM lifecycles in the abnormal file (4 positives). Models trained only on normal files (1,867 complete normal lifecycles).

| Detector | Unit | Result |
|---|---|---|
| Any WARNING/ERROR line for the VM | VM | 0 VMs flagged. **Misses all 4.** |
| Unseen event bigram (DeepLog-like, templates only) | VM | AUC 0.50. **Misses all 4.** |
| Per-minute template-count vectors + IsolationForest | minute | AUC 0.76 on only 7 positive minutes. Labeled minutes have slightly *fewer* lines (117 vs 130 per minute) because compute goes silent. |
| Rule: spawn time > normal max (22.56 s) | VM | TP 4, FP 1 (d7d68893), FN 0. AUC 1.00 |
| Rule: Creating image -> VM Started > normal max (15.30 s) | VM | TP 4, FP 1 (d7d68893), FN 0. Thresholds from normal1 give 0/1,313 false alarms in normal2 (spawn-time rule from normal1: 2/1,313) |
| Rule: client polls per VM > 30 (api only) | VM | TP 4, FP 1 (d7d68893), FN 0 |
| Rule: compute silent > 13.85 s | gap | 6 gaps, all inside labeled VMs or d7d68893. 0 in normal2 |
| Robust z-score over 10 timing/latency features, threshold = 99.5th pct of normal | VM | AUC 0.995. TP 4, FP 2 |
| IsolationForest over the same features | VM | AUC 1.00. Labeled VMs ranked 1-4 |

**The labeled anomalies are trivially separable once you extract timings, and invisible if you look only at levels, templates or counts.** With 4 positives (2 incidents), every metric above has huge uncertainty. Do not report precision/recall as if they meant much.

---

## 11. Verdict for LogPulse

| Capability / scenario | Fit | Why |
|---|---|---|
| (1) Understand logs | **Good** | Clean, fully parseable, 99 templates, rich structured fields (HTTP status, latency, sizes, durations). Good for teaching an "explain this log" agent. |
| (2) Detect anomalies | **Good for timing anomalies, poor as a benchmark** | Timings detect them perfectly. But there are only 4 labeled VMs (2 bursts), 1 likely unlabeled positive, and an unlabeled outage inside "normal". |
| (3) Correlate across services/time | **Good (api <-> compute)** | Request id and instance id give exact traces. No scheduler hop, single host, and Keystone/Neutron/libvirt are visible only indirectly. |
| Scenario: multiple service errors, root cause in one service | **Partial** | Not "multiple services erroring". The honest stories are: (A) compute slow -> API sees more polling; (B) Keystone 503 -> nova-api CRITICAL -> workload stops -> compute keeps a stranded VM; (C) delete in one path -> ERROR in a periodic task. |
| Scenario: increasing errors before failure | **No** | The abnormal file has zero errors. Errors in normal files are isolated benign events. |
| Scenario: CPU/memory rising before degradation | **No** | No utilization metrics exist (allocation only, flat). |
| Scenario: response-time spike before outage | **Weak / negative** | API latency does not move for the labeled anomalies. The 06:25 outage has its slowest calls *after* the failure, and its pre-failure spikes match the night-time base rate. Operation duration (spawn time) is the latency that works. |
| Scenario: normal spikes vs real anomalies | **Good** | Many benign "alarming" signals (404s, ERROR tracebacks, latency spikes, WARNING floods) next to real ones. See section 8. |
| (4) Predict before failure | **Weak** | Only in-flight early warning with 14-36 s lead time (stuck boot phase, compute silence). No multi-minute precursors. |
| (5) Recommend actions | **Some material** | Phase localisation ("image creation on host cp-1 is slow -> check hypervisor disk / image backend"). Identity outage at log-rotation time -> "check Keystone/Apache reload during logrotate; the workload client does not retry after a 503; clean up stranded VM 96c58299". |

**Pitfalls**
1. **Tiny label set:** 4 VMs = 2 incidents. Report per-incident results, show examples, and avoid headline F1 scores.
2. **"Normal" is not clean:** the 06:25 identity outage, plus 5.6 h of idle logs after it in normal2. Exclude normal2 after 06:25 when learning "normal behaviour", or label it as an incident.
3. **Lines vs events:** one traceback = 24 ERROR lines. Collapse multi-line events before counting.
4. **Severity is misleading:** every labeled anomaly is INFO, and most ERRORs are benign.
5. **Labels are per VM with no timestamps.** Derive anomaly windows from the VM's own lines (claim -> VM Stopped).
6. **The abnormal file is short (2.3 h) and was recorded on a different day.** VMs cut off at file boundaries have partial lifecycles (195 of 198 complete in the abnormal file).
7. **The loghub 2k sample has no anomalies.** Always use the full files.

**Recommended use in the demo:** use OpenStack as the **cross-service tracing + latency anomaly + "is this alarming log actually normal?"** dataset. Concretely: (a) build per-VM traces by request/instance id and show Fig. 4/5 (root cause = compute boot phase, symptom = API polling, API latency fine); (b) a "silence/stuck-phase" detector with in-flight alerts and zero false alarms on normal2; (c) the 06:25 identity incident as the cross-service outage story (external dependency -> API CRITICAL -> workload stops -> stranded VM); (d) a "benign noise" library (404s, image-cache race, WARNING floods). Do not use it for CPU/memory trends or for error-rate-ramp forecasting.

---

### Files
- Scripts: `scripts/parse_openstack.py` (raw -> parquet), `scripts/eda_openstack.py` (all numbers + figures), `scripts/plotstyle.py`.
- Data: `/home/sinha/code/bosch/data/processed/OpenStack.parquet`.
- Figures: `figures/os_volume_by_service.png`, `os_spawn_time_anomalies.png`, `os_api_latency.png`, `os_instance_timeline.png`, `os_cross_service_symptoms.png`, `os_incident_0625.png`.
