import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import httpx
from day15 import runtime
from day16.api import create_app, LIMIT
from day16.service import FIXTURE, load


class ServiceTests(unittest.TestCase):
    def test_historical_rejects_fixture(self):
        with self.assertRaises(ValueError):
            load(FIXTURE)

    def test_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            raw = (FIXTURE/"model.json").read_bytes()+b" "
            (Path(d)/"model.json").write_bytes(raw)
            (Path(d)/"model.sha256").write_text(runtime.digest(raw))
            with self.assertRaises(ValueError):
                load(d,True)

    def test_bad_probe(self):
        with patch("day16.service.DEMO_EXPECTED",(0,0)):
            with self.assertRaises(ValueError):
                load(FIXTURE,True)


class API(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app=create_app(FIXTURE,demo=True)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client=await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),base_url="http://127.0.0.1:8016"))
        self.m=self.app.state.model
        self.row=self.m["probe"]

    async def send(self, raw, status, media="application/json", **headers):
        r=await self.client.post("/v1/predict",content=raw,headers={"Content-Type":media,**headers})
        self.assertEqual(r.status_code,status)
        if status!=200:
            self.assertEqual(set(r.json()),{"error"})
        return r

    async def test_alive(self):
        self.assertEqual((await self.client.get("/health")).json(),{"status":"alive"})

    async def test_ready(self):
        self.assertTrue((await self.client.get("/ready")).json()["synthetic"])

    async def test_unavailable(self):
        with tempfile.TemporaryDirectory() as d:
            app=create_app(d)
            with self.assertLogs("sleepwise.api",level="ERROR"):
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                                 base_url="http://localhost") as c:
                        self.assertEqual((await c.get("/health")).status_code,200)
                        for path in ["/ready","/v1/model","/v1/example"]:
                            self.assertEqual((await c.get(path)).status_code,503)
                        self.assertEqual((await c.post("/v1/predict",json={})).status_code,503)

    async def test_metadata(self):
        m=(await self.client.get("/v1/model")).json()
        self.assertEqual(m["features"],runtime.FIELDS)
        self.assertFalse(m["calibrated"])
        self.assertNotIn("trees",str(m))

    async def test_example(self):
        self.assertEqual((await self.client.get("/v1/example")).json(),self.row)

    async def test_docs(self):
        html=(await self.client.get("/docs")).text
        self.assertIn("/v1/predict",html)
        self.assertNotIn("https://",html)

    async def test_schema(self):
        spec=(await self.client.get("/openapi.json")).json()
        schema=spec["paths"]["/v1/predict"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        self.assertEqual(set(schema["required"]),set(runtime.FIELDS))
        self.assertFalse(schema["additionalProperties"])

    async def test_parity(self):
        rows=[self.row]
        for k,vs in (self.m["schema"]["bounds"]|self.m["schema"]["categories"]).items():
            rows.extend({**self.row,k:v} for v in vs)
        for row in rows:
            out=(await self.send(json.dumps(row),200)).json()
            self.assertEqual(out,dict(runtime.predict(self.m,row),threshold=.5,version="synthetic-test"))

    async def test_missing(self):
        for key in self.row:
            await self.send(json.dumps({k:v for k,v in self.row.items() if k!=key}),422)

    async def test_target(self):
        await self.send(json.dumps(dict(self.row,Low_Sleep_Quality=1)),422)

    async def test_extra(self):
        await self.send(json.dumps(dict(self.row,patient_id=12)),422)

    async def test_wrong_type(self):
        for v in (True,False,None,"35",[],{}):
            await self.send(json.dumps(dict(self.row,Age=v)),422)

    async def test_unknown(self):
        for k in runtime.CAT:
            await self.send(json.dumps({**self.row,k:"never-seen"}),422)

    async def test_range(self):
        for k,(lo,hi) in self.m["schema"]["bounds"].items():
            for v in (lo-1,hi+1):
                await self.send(json.dumps({**self.row,k:v}),422)

    async def test_constants(self):
        for v in (math.inf,-math.inf,math.nan):
            await self.send(json.dumps(dict(self.row,Age=v)),400)

    async def test_duplicate(self):
        await self.send('{"Age":1,"Age":2}',400)

    async def test_malformed(self):
        for v in (b"",b"\xff",b"{",b"["*1500):
            await self.send(v,400)

    async def test_array(self):
        await self.send(json.dumps([self.row]),422)

    async def test_large(self):
        await self.send(b" "*(LIMIT+1),413)

    async def test_wrong_type_header(self):
        await self.send("{}",415,"text/plain")

    async def test_compression(self):
        await self.send("{}",415,**{"Content-Encoding":"gzip"})

    async def test_query(self):
        r=await self.client.get("/health?name=placeholder")
        self.assertEqual(r.status_code,400)
        self.assertNotIn("placeholder",r.text)

    async def test_host(self):
        await self.send("{}",403,Host="example.com")

    async def test_foreign_origin(self):
        await self.send("{}",403,Origin="https://example.com")

    async def test_same_origin(self):
        await self.send(json.dumps(self.row),200,Origin="http://127.0.0.1:8016")

    async def test_request_id(self):
        a,b=[await self.client.get("/health") for _ in range(2)]
        self.assertNotEqual(a.headers["x-request-id"],b.headers["x-request-id"])
        self.assertEqual(a.headers["cache-control"],"no-store")

    async def test_safe_logging(self):
        with self.assertLogs("sleepwise.api",level="INFO") as records:
            r=await self.send(json.dumps(dict(self.row,Occupation="PRIVATE_VALUE")),422)
        self.assertNotIn("PRIVATE_VALUE",r.text+str(records.output))

    async def test_internal_error(self):
        with patch("day16.api.runtime.predict",side_effect=RuntimeError("PRIVATE_VALUE")):
            r=await self.send(json.dumps(self.row),500)
            self.assertNotIn("PRIVATE_VALUE",r.text)

    async def test_method(self):
        self.assertEqual((await self.client.get("/v1/predict")).status_code,405)

    async def test_no_reload(self):
        with patch("day16.api.load",side_effect=AssertionError):
            await self.send(json.dumps(self.row),200)
