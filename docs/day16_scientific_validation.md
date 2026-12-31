# Sleepwise AI | Day 16 scientific validation audit

**Scope** — Local FastAPI inference for frozen Day 15 research models
**Implementation** — Branch `day16-inference-api`, commit `237abb5`
**Finding** — Synthetic API parity passed. Historical Windows API parity remains unconfirmed in the supplied evidence.

## Evidence reviewed

| Check | Result | Evidence and limits |
|---|---|---|
| Git publication | Passed | Windows transcript shows 12 files, 1,251 insertions, successful push, upstream tracking and a clean working tree. |
| Staging review | Passed for listed paths | No files under reports/ appeared in the commit. The only model path was day16/tests/fixture/model.json. The transcript alone cannot establish file contents. |
| Whitespace | Passed | git diff --cached --check printed no diagnostics. Git warned about future CRLF conversion for docs.html and requirements.txt. |
| Automated tests | 34 passed | Review workspace, Linux, Python 3.12.16, supplied Day 16 package. Windows results were not included in the Git log. |
| Live synthetic HTTP | Passed | Uvicorn served a loopback request on an ephemeral port. Both probabilities matched the direct runtime with absolute difference 0.0 and both decisions matched. |
| Historical Windows service | Pending evidence | Run the checks below against the private Day 15 artifact. |

The review used the packaged source and the submitted Git transcript. It did not independently fetch the remote commit.

## Model identity and validation boundary

The API calls the Day 15 runtime with frozen parameters. It introduces no new fitting, feature selection, calibration, fold generation or threshold search. The historical five-fold duplicate-aware evaluation remains separate from the Day 15 grouped development search and full-data refits. The API adds no independent observations.

| Historical model | Candidate | Expected artificial probe probability | Decision at 0.5 |
|---|---|---:|---:|
| L1 logistic regression, primary | lr_04 | 0.01384538048390509 | 0 |
| Gradient boosting, challenger | gb_11 | 0.037392682717573344 | 0 |

These are expected startup values from day16/service.py. A decision is 1 when the uncalibrated score is at least 0.5. No selective deferral policy is applied. A rejected input has no prediction and must never be counted as a negative result.

The historical model SHA-256 pin is
`d83e41d13fdaaa64be85c9ae2a02c455dd078d210f8eed23ccf6427b38df7415`.

The synthetic fixture SHA-256 measured in the review workspace is
`3157097a1f5a7577e3faac853458b0a96fe128582db1c56ae1b566c3f1624fb3`.
Its challenger is gb_05. The fixture is explicitly selected in tests. The local Git attribute disables line-ending conversion for this file.

## Windows confirmation procedure

Use the API environment and repository root in both CMD windows. In the first window run the following commands.

```cmd
git rev-parse --short HEAD
python -V
python -m pip check
python -m unittest discover -s day16/tests -v
python -m day16.serve
```

Leave the server running. In the second window run the historical smoke test.

```cmd
python -m day16.smoke
```

Record the tested commit, Python version, test count, endpoint status codes and final smoke result. A healthy process can still have an unavailable model. Require readiness as well as liveness.

- Expect HTTP 200 from /health, /ready, /v1/model, /v1/example and /openapi.json.
- Require the historical candidate IDs, the artificial probe, version v1, research-only flag, synthetic false and threshold 0.5.
- For a valid POST to /v1/predict, require HTTP 200, absolute probability difference at most 1e-12 for each model and exact decision agreement with the direct runtime.
- For the intentional request containing Low_Sleep_Quality, expect HTTP 422 with invalid_profile.
- Confirm the final line reads `Day 16 live checks passed historical`. Stop the server with Ctrl+C.

If readiness fails, verify the local artifact and its pin before proceeding. Keep historical model files and profile-level reports private. Never substitute the test fixture to obtain a passing historical check.

## Scientific interpretation

The same scoring function is used on both sides of the HTTP comparison. This can reveal transport or configuration errors while missing defects shared by both paths. A single artificial probe also leaves most of the input space untested. Retain separate evidence for model conversion and grouped predictive performance.

The service is limited to local research using artificial profiles. Passing these checks establishes neither clinical accuracy nor calibration, fairness, security for public hosting or suitability for patient care. Keep the service on loopback. Before broader use, independently evaluate the frozen system on a suitable external cohort and assess privacy, authentication, access controls and failure handling.
