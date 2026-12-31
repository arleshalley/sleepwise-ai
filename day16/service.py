"""Local transport for frozen Day 15 parameters. No training dependencies."""
import logging
import math
from pathlib import Path
from day15 import runtime

PIN = "d83e41d13fdaaa64be85c9ae2a02c455dd078d210f8eed23ccf6427b38df7415"
DEMO_PIN = "3157097a1f5a7577e3faac853458b0a96fe128582db1c56ae1b566c3f1624fb3"
ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "reports/day15/v1"
FIXTURE = ROOT / "day16/tests/fixture"
FAMILIES = ("logistic","gradient_boosting")
EXPECTED = (0.01384538048390509,0.037392682717573344)
DEMO_EXPECTED = (0.5364505044960801,0.5317976895972085)
LOG = logging.getLogger("sleepwise.api")


def load(directory=BUNDLE, demo=False):
    model = runtime.read_model(directory, demo, DEMO_PIN if demo else PIN)
    ids = ["lr_04", "gb_05" if demo else "gb_11"]
    runtime.require(model["winners"] == dict(zip(FAMILIES, ids)), "Candidate mismatch")
    probe = runtime.predict(model,model["probe"])
    for f, expected in zip(FAMILIES, DEMO_EXPECTED if demo else EXPECTED):
        result = probe[f]
        runtime.require(math.isclose(result["probability"],expected,abs_tol=1e-12,rel_tol=0)
                        and result["decision"] == int(expected >= .5), "Probe mismatch")
    return model
