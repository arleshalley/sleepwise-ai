"""Check the live historical service using only the Day 15 artificial probe."""
import json
import http.client
from day15 import runtime
from .service import load, FAMILIES


def call(path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1",8016,timeout=8)
    try:
        conn.request("GET" if body is None else "POST",path,
                     None if body is None else json.dumps(body),
                     {"Content-Type":"application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        print(path,response.status)
        return response.status,data
    finally:
        conn.close()


def check(model, exchange=call):
    require = runtime.require
    for path in ["/health","/ready","/v1/model","/v1/example","/openapi.json"]:
        status,data = exchange(path)
        require(status==200,"Service failed "+path)
        if path == "/v1/example":
            require(data==model["probe"],"Probe mismatch")
        if path == "/v1/model":
            require(data["synthetic"] is model["synthetic"] and data["candidates"]==model["winners"],
                    "Wrong service")
    status,result = exchange("/v1/predict",model["probe"])
    reference = runtime.predict(model,model["probe"])
    require(status==200 and result["research_only"] is True and result["threshold"]==.5
            and result["synthetic"] is model["synthetic"]
            and result["version"]==("synthetic-test" if model["synthetic"] else "v1"),"Wrong result")
    for k in FAMILIES:
        delta = abs(result[k]["probability"]-reference[k]["probability"])
        require(delta<=1e-12 and result[k]["decision"]==reference[k]["decision"], "Parity failed")
        print(k,"absolute difference",delta,"decision matched")
    status,body = exchange("/v1/predict",dict(model["probe"],Low_Sleep_Quality=1))
    require(status==422 and body=={"error":"invalid_profile"},"Invalid data handling")
    print("Day 16 live checks passed", "synthetic" if model["synthetic"] else "historical")


if __name__=="__main__":
    check(load())
