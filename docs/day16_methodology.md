# Day 16 | Local inference API for the frozen research artifact

## Purpose and boundaries

The API transports the Day 15 research scores. It performs no model selection, new splitting, calibration or training. The input is one invented profile per request. The target is a recorded sleep-quality label. A positive score is not a diagnosis. No clinical action, subgroup adjustment, entropy gate or automatic choice between models is implemented.

Use this on one trusted computer with test data only. The server binds to 127.0.0.1 on port 8016 and runs one process without reload. The design assumes a controlled local account. It has no authentication, TLS, rate limiting or multi-user isolation. Other local programs can call it. Do not expose it through a public port, tunnel or network proxy.

## Implementation

| Module | Responsibility |
|---|---|
| service.py | Enforce a separately recorded digest, candidate IDs and probe outputs |
| api.py | Lifespan, strict input and response contracts, errors and request IDs |
| serve.py | Launch one local Uvicorn worker with access logs disabled |
| docs.html | Offline interactive request editor using a generated example |
| smoke.py | Compare live responses to the standalone Day 15 runtime |
| tests | Exercise request handling, integrity failures and real HTTP transport |

The historical path loads reports/day15/v1/model.json once into memory. The expected SHA-256 is fixed in source at d83e41d13fdaaa64be85c9ae2a02c455dd078d210f8eed23ccf6427b38df7415. The service hashes the same bytes it parses. Editing the adjacent checksum cannot authorize another model. The reference digest is only as trustworthy as the checked-out code. An intentional future release needs separate review and updated expectations. Restart to load a new release. Readiness describes the in-memory model. It does not continuously inspect disk.

At startup the Day 15 reader checks the format, historical mode, feature list, target and threshold. The service verifies lr_04 and gb_11 and compares the artificial probe with the archived scores 0.01384538048390509 and 0.037392682717573344. Absolute tolerance is 1e-12 and decisions must match exactly. Expected startup failures leave scoring disabled. There is no synthetic fallback. The separately pinned test fixture was generated with the Day 9 synthetic generator and Day 15 exporter. It contains invented data only and uses gb_05. Only tests explicitly request this mode.

## HTTP contract

| Method and path | Purpose |
|---|---|
| GET /health | Process responds with alive |
| GET /ready | Model available after startup checks, otherwise 503 |
| GET /v1/model | Candidate IDs, version, features, threshold and research flags |
| GET /v1/example | Artificial Day 15 midpoint probe with first observed category choices |
| POST /v1/predict | Validate a single JSON object and return both scores |
| GET /openapi.json | Machine-readable API description |
| GET /docs | Local interactive page, with no external scripts |

A laboratory instrument can power on while its quality control check fails. Liveness is the power indicator. Readiness requires both the approved artifact and the expected control result. Neither proves the assay works in an independent population.

Use application/json, UTF-8, no compression and no query strings. The body limit is 8,192 bytes. Required categorical keys are Gender, Occupation and BMI Category. Numeric keys are Age, Sleep Duration, Physical Activity Level, Stress Level, Systolic_BP and Heart Rate. Preserve the original units and spelling. Missing or extra fields, unseen labels, nulls, booleans, numeric strings and values outside observed numeric bounds receive no score. The private model provides category vocabularies and numeric limits. OpenAPI documents types and keys. The service enforces the additional fitted constraints at runtime. These are engineering limits, not medical reference ranges.

For model m, the runtime returns p_m and h_m = 1[p_m ≥ 0.5]. The response contains version, research_only, synthetic, threshold, logistic and gradient_boosting. Each model entry contains probability and decision. The scores are uncalibrated. A rejected request is distinct from class 0. The smoke check compares the HTTP scores with the direct runtime using Δ_m = |p_HTTP − p_direct| ≤ 10⁻¹². It checks decisions and rejects a request with an added target. These tests verify transport and implementation consistency only.

## Error handling and privacy

| Status | Meaning |
|---|---|
| 400 | Malformed or duplicate JSON keys, invalid constants or query supplied |
| 403 | Unexpected host or cross-origin browser request |
| 404 / 405 | Unknown route or unsupported method |
| 413 | Request body exceeds limit |
| 415 | Unsupported media type or content encoding |
| 422 | Input fails schema, vocabulary or range checks |
| 500 | Internal failure, no score returned |
| 503 | Model unavailable |

Application request logs contain a generated request ID and status. The application does not persist submissions. Responses request no caching. Invalid inputs and exception details are excluded from application error messages. These controls do not cover OS logs, browser history, infrastructure or every malformed network request. The offline page sends requests only to this local service. Avoid real records and identifiers.

## Evidence and next checks

The synthetic tests include modified model bytes, wrong mode, bad probe, startup failure, duplicate fields, invalid types, bounds, header handling, response privacy and endpoint parity. The live loopback test starts an ephemeral server and shuts it down. The separate Windows smoke command uses the actual pinned v1 file. Preserve the result with the installed package versions. Historical grouped evaluation, calibration limitations, missing-data sensitivity and subgroup disparities remain unchanged. An independent study would need to track acceptance, errors and unresolved cases as well as user workflow.

## Implementation references

- [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
- [Pydantic strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/)
- [Uvicorn server settings](https://www.uvicorn.org/settings/)
