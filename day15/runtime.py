"""Portable research inference. Standard library only."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

FIELDS = ["Gender", "Age", "Occupation", "Sleep Duration", "Physical Activity Level",
          "Stress Level", "BMI Category", "Systolic_BP", "Heart Rate"]
CAT = ["Gender", "Occupation", "BMI Category"]
NUM = [name for name in FIELDS if name not in CAT]
DEFAULT = "reports/day15/v1"
FORMAT = "sleepwise-research-1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def parse(data):
    return json.loads(data, object_pairs_hook=unique)


def read_model(directory, synthetic=False, pin=None):
    raw = (Path(directory) / "model.json").read_bytes()
    if pin is None:
        pin = (Path(directory) / "model.sha256").read_text().strip()
    require(digest(raw) == pin, "Model digest mismatch")
    m = parse(raw)
    require(m["format"] == FORMAT and m["synthetic"] is synthetic and
            m["threshold"] == .5 and m["features"] == FIELDS and
            m["target"] == "Low_Sleep_Quality", "Wrong mode, contract or threshold")
    return m


def encode(schema, row):
    require(isinstance(row, dict) and set(row) == set(FIELDS), "Expected exactly nine fields")
    x = []
    for k in NUM:
        v = row[k]
        lo, hi = schema["bounds"][k]
        require(type(v) in (int, float) and lo <= v <= hi and math.isfinite(v),
                "Missing, invalid or outside development range: " + k)
        x.append(float(v))
    for k in CAT:
        values = schema["categories"][k]
        require(type(row[k]) is str and row[k] in values, "Unknown category: " + k)
        x.extend(float(row[k] == value) for value in values)
    return x


def sigmoid(z):
    require(math.isfinite(z), "Nonfinite model score")
    t = math.exp(-abs(z))
    return 1/(1+t) if z >= 0 else t/(1+t)


def leaf(nodes, x):
    i = 0
    for _ in nodes:
        require(0 <= i < len(nodes), "Invalid tree edge")
        node = nodes[i]
        if len(node) == 1:
            return node[0]
        feature, cut, left, right = node
        require(0 <= feature < len(x), "Invalid split")
        i = left if x[feature] <= cut else right
    raise ValueError("Tree cycle")


def predict(model, row):
    raw = encode(model["schema"], row)
    lr, gb = model["logistic"], model["gradient_boosting"]
    x = [(v-m)/s for v,m,s in zip(raw[:len(NUM)],lr["mean"],lr["scale"],strict=True)]
    x.extend(raw[len(NUM):])
    a = lr["intercept"] + math.fsum(v*w for v,w in zip(x,lr["coef"],strict=True))
    # sklearn tree comparisons use single-precision inputs and double-precision cuts.
    xt = [struct.unpack("f", struct.pack("f", v))[0] for v in raw]
    b = gb["initial"]
    for tree in gb["trees"]:
        b += gb["rate"] * leaf(tree, xt)
    result = {"synthetic": model["synthetic"], "research_only": True}
    for family, z in (("logistic", a), ("gradient_boosting", b)):
        p = sigmoid(z)
        result[family] = {"probability": p, "decision": int(p >= .5)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default=DEFAULT)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--sha256", help="Independent trusted model digest")
    parser.add_argument("--input", help="One JSON object, defaults to the artificial probe")
    args = parser.parse_args()
    model = read_model(args.bundle, args.synthetic, args.sha256)
    row = parse(Path(args.input).read_bytes()) if args.input else model["probe"]
    print(json.dumps(predict(model, row), indent=2, allow_nan=False))
