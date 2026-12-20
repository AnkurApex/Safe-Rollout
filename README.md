# Safe Model Rollout Platform



https://github.com/user-attachments/assets/d58d44cc-7f3d-40d9-aefd-71f19ea4575d



A small platform that tests a new ML model on live traffic before it replaces the old one. It sends the new model a little traffic at a time, watches the numbers, and rolls back on its own if the model looks worse.

[Dashboard demo](docs/demo.gif)

## The problem

Say a food-delivery app has a model that predicts delivery time. The current model (`v1`) is off by about 2.5 minutes on average. A new model (`v2`) scored better on test data. Is it safe to switch everyone over?

Not always. A model can score better overall and still fail for one group, for example rainy deliveries. Normal deployment checks only watch for crashes and slow responses, so they miss that.

This project checks the quality of the predictions themselves, not only whether the service is up.

## How it works

```mermaid
flowchart LR
    C[Client requests] --> R[FastAPI router]
    R -->|v1 always runs| M1[v1 model]
    R -->|shadow or canary| M2[v2 model]
    R --> DB[(SQLite metrics)]
    L[Late labels] --> DB
    DB --> E[Decision engine]
    E -->|promote, hold, rollback| CFG[Rollout config]
    CFG --> R
    DB --> D[Streamlit dashboard]
    D -->|manual override| E
    REG[(MLflow registry)] --> R
```

The router has three modes:

| Mode | What happens |
|---|---|
| `off` | Only `v1` runs. This is where traffic goes after a rollback. |
| `shadow` | `v1` answers every request. `v2` runs too, and both predictions are logged, but users never see `v2`'s answer. |
| `canary` | A share of users get `v2`'s answer. Each user is assigned by a hash of their ID, so the same user always gets the same model. |

In `canary` mode the controller moves through 10%, 25%, 50% and 100% of users. It checks the rules at each step and moves on only if they pass.

`v1` runs on every request, even in `canary` mode. That means both models predict the same requests, so the comparison is fair.

I did not build a separate A/B mode. Canary with a paired comparison covers the same need here.

## What the engine checks

The rules live in `engine/rules.yaml`. After each window of traffic the engine returns one of three verdicts: `OK`, `BAD`, or `HOLD` (not enough data yet).

- **Overall error.** Compares `v2`'s error to `v1`'s on the same requests, once enough true labels have arrived.
- **Slice error.** Does the same comparison for rainy trips, heavy traffic and long distances. This catches a model that is better on average but worse for one group.
- **Prediction shift (PSI).** Measures whether `v2`'s predictions have a different shape from `v1`'s. It works without labels.
- **Disagreement.** The average gap between `v1`'s and `v2`'s predictions. It also works without labels.
- **Latency.** Compares p95 latency, with a minimum absolute gap so tiny differences do not count.
- **Minimum samples and confirmation.** The engine will not decide on too little data, and a bad verdict has to repeat in two windows in a row before it rolls back.

One rule is worth spelling out. **Checks that work without labels can trigger a rollback. Only real labels can allow a promotion.** True delivery times arrive late, so a model gets stopped on early warning signs but only goes up on proof.

Rollback is a config change. The router reads `rollout_config.json` on every request, so traffic moves back to `v1` on the next request. If that file is missing or broken, the router serves `v1`.

## The four test models

All four are versions of `delivery_time_model` in the MLflow registry.

| Alias | Model | Overall error | Notes |
|---|---|---|---|
| `champion` | Linear regression (`v1`) | 2.52 min | Heavy-traffic error 3.33 min |
| `candidate` | Gradient boosting | 2.05 min | Better everywhere. Should be promoted. |
| `bad-candidate` | Trained only on light-traffic dry trips | 10.09 min | Heavy-traffic error 22.38 min. Should be rolled back fast. |
| `silent-candidate` | Trained only on dry trips | 2.29 min | Better than `v1` overall, but rain error is 3.22 min vs 2.56 for `v1`. The hard case. |

## Results

### 1. The silent failure, with and without slice checks

I ran `silent-candidate` with true labels delayed by 5 seconds.

- **Slice checks off:** the model was promoted to 100% in 102.6 s. Its overall error looked better than `v1`'s, so nothing stopped it.
- **Slice checks on (`min_slice_samples: 30`):** it passed 10% and 25%, then was rolled back at 50% in 108.0 s. The reason logged was `slice 'rain' error +54.1% worse (n=45)`.

So the slice check works, but in the live runs it caught the problem only at the 50% stage. Rainy trips are about 20% of traffic, so small stages gather too few rainy samples to judge.

The same result held inside Docker: rollback at 50%, rain slice +57.8% worse (n=53).

### 2. Choosing the slice threshold (simulation)

I simulated 300 rollouts for each setting, using `min_samples = 100` and `confirm_windows = 2`.

| `min_slice_samples` | Scenario | Rolled back | Wrong decisions | Median stage | Median `v2` requests exposed |
|---:|---|---:|---:|---:|---:|
| 30 | `good` | 0.3% | 0.3% | n/a | n/a |
| 30 | `silent` | 99.7% | 0.3% | 10% | 255 |
| 30 | `bad` | 100% | 0% | 10% | 174 |
| 60 | `good` | 0% | 0% | n/a | n/a |
| 60 | `silent` | 98.3% | 1.7% | 50% | 1,178 |
| 60 | `bad` | 100% | 0% | 10% | 176 |
| 100 | `good` | 0% | 0% | n/a | n/a |
| 100 | `silent` | 92.3% | 7.7% | 100% | 1,900 |
| 100 | `bad` | 100% | 0% | 10% | 179 |

I chose `30`. It had one false rollback in 300 runs on the good model, and it caught the silent model earliest with the fewest requests exposed. A higher limit lets the silent model reach more users before it is caught.

Read this carefully: the simulation gives labels instantly, and the live runs delay them. That is why the simulation catches the silent model at 10% and the live runs catch it at 50%. Treat the live result as the realistic one. Also, "1 in 300" is a small count, so read it as "low", not as a precise rate.

### 3. Rollback speed (`bad-candidate`)

| Measure | Value |
|---|---|
| Time to detect (stage start to rollback decision) | 52.1 s |
| Time to switch traffic (config change to the next request served by `v1`) | 12.9 ms |

The 52 s is mostly waiting for enough samples at 10% traffic and for two bad windows in a row. The switch itself is one config write.

### 4. Load test

I used Locust with 50 users for 60 seconds per run, three runs per mode, on one Uvicorn worker on a laptop. Each run started with a fresh `metrics.db` and 10 warm-up requests.

| Mode | Throughput (3 runs) |
|---|---|
| `off` (`v1` only) | 176 to 190 req/s |
| `shadow` (`v1` and `v2`) | 154 to 175 req/s |
| `canary` (50% `v2`) | 133 to 160 req/s |

Shadow mode costs roughly 10% of throughput here, but the ranges overlap, so I would not trust a precise number. Canary came out slowest, which should not happen, because it runs `v2` on only half the requests. I think that is run-to-run noise on a laptop. Latency numbers are left out on purpose: with 50 users on one worker, most of the delay is requests waiting in line.

### 5. A bug the load test found

Under load, some requests failed with HTTP 500. The cause was `sqlite3.OperationalError: database is locked`: many requests writing to SQLite at once.

A logging problem should never break an answer for a user, so I separated the two:

- If the metrics write fails, the request still succeeds and `dropped_writes` goes up (visible at `GET /health`).
- If `v2` fails, the user gets `v1`'s answer.

After the fix, a 60-second run at 50 users handled about 9,200 requests with 0 failures. 6 metrics writes were dropped, about 0.07%. A unit test covers the `v2` failure case.

## Quick start

With Docker:

```bash
docker compose up --build                       # good model (candidate)
docker compose --profile demo up simulator      # second terminal: sends traffic
```

Open `http://localhost:8501` for the dashboard. To try the other models:

```bash
docker compose down -v
CANDIDATE_ALIAS=bad-candidate docker compose up --build      # Mac/Linux
# PowerShell: $env:CANDIDATE_ALIAS="bad-candidate"; docker compose up --build
```

Use `silent-candidate` for the silent-failure demo.

Run the tests (20 tests, after training the models once):

```bash
pytest -q
```

The dashboard also has buttons for a manual rollback, pause and resume.

## Design decisions

- **Same requests for both models.** `v1` always runs, so I compare errors on identical requests instead of on different users. This removes a lot of noise.
- **Minimum samples and two windows in a row.** Without them, one unlucky early batch can cause a false rollback.
- **Rollback is a config write, not a redeploy.** It takes effect on the next request.
- **Serving never depends on logging or on `v2`.** Both can fail without affecting the user.

## Limitations

- All traffic is simulated, generated from a synthetic delivery dataset.
- The experiment in section 2 uses instant labels and made-up latency, so it tests the quality rules only.
- Thresholds in `rules.yaml` were tuned on simulated data and would need retuning on real traffic.
- One Uvicorn worker writes to local SQLite. Under load a small share of metrics writes is dropped. The counter lives in memory and resets when the router restarts.
- The load-test numbers come from a laptop with only three runs per mode.
- Small canary stages have few samples, so slice checks can only catch problems at later stages.

## How I would scale it

- Use Argo Rollouts or KServe with service-mesh traffic splitting instead of the custom router and controller.
- Send prediction and label events through Kafka into PostgreSQL, with Prometheus and Grafana for metrics.
- Take slice attributes from a feature store.

## Project structure

| Folder | Contents |
|---|---|
| `models/` | Data generation, model training and MLflow registration |
| `router/` | FastAPI router with `/predict`, `/config`, `/label` and `/health` |
| `metrics/` | SQLite storage for requests, labels and rollout events |
| `engine/` | Rules file, evaluator and rollout controller |
| `dashboard/` | Streamlit dashboard and manual override |
| `simulator/` | Traffic and delayed-label generator, plus an offline analyzer |
| `experiments/` | Simulated rollouts for choosing thresholds |
| `tests/` | Evaluator, router and controller tests |
| `loadtest/` | Locust load test |
