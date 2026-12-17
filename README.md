# LLMOps Assignment 3: Deploying and Operating an LLM Service

This service runs the instructor-selected sshleifer/tiny-gpt2 model behind FastAPI.

## Setup and validation

Use Python 3.11 in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make check
make run
# In another terminal:
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"text":"The database connection is failing."}'
curl http://localhost:8000/metrics
make build
docker run -p 8000:8000 llmops-assignment-3
```

Tests mock the model; real inference downloads weights on its first request.
The GitHub Actions workflow runs lint, tests, a Docker build and real API checks.

## Implementation

- Model loading is lazy, cached and protected by a lock.
- The service rejects blank, non-string and overlong inputs.
- Pydantic validates HTTP input; inference failures return a generic HTTP 503.
- Request counts include attempted inference; latency is recorded even on failure.
- The health endpoint reports API liveness without forcing a model download.

## Operational Analysis

1. **Load once:** Reusing weights avoids repeated downloads, initialization cost and memory churn. A lock prevents duplicate cold-start loads.
2. **Health:** A cheap liveness endpoint helps operators and orchestrators detect whether the API can respond. It does not guarantee model readiness; a separate readiness probe would be appropriate for production.
3. **Inference failures:** Log the exception internally, record latency, and return a generic 503 response without exposing internal paths or credentials. Clients can retry with bounded backoff.
4. **Separation:** Model code owns tokenization and generation, the service owns validation and timing, and the API owns HTTP status codes and schemas. Each layer can be tested independently.
5. **Production metrics:** Monitor request rate, error rate, p50/p95/p99 latency, queue depth, input/output token counts, cold-start time, throughput, memory/GPU utilization, model version and output quality.
6. **Limitations:** Metrics reset on restart and are per process. There is no authentication, rate limiting, durable monitoring, batching or request queue. The tiny model is useful for an operational demonstration but cannot reliably diagnose real incidents. CPU inference blocks a worker, and cold-start downloads require network access. The service has no production readiness or autoscaling policy.

## AI assistance

Implementation assistance was provided by ChatGPT/Codex. Generated code was reviewed against the assignment tests; GitHub Actions records validation results.
