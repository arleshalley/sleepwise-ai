"""A real loopback server on an ephemeral port. No historical files needed."""
from contextlib import closing
from http.client import HTTPConnection
import json
import socket
import threading
import time
import unittest
import uvicorn
from day16.api import create_app
from day16.service import FIXTURE,load
from day16.smoke import check


class Loopback(unittest.TestCase):
    def test_http(self):
        with closing(socket.socket()) as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
            server=uvicorn.Server(uvicorn.Config(create_app(FIXTURE,demo=True),log_config=None,
                                    access_log=False,ws="none",proxy_headers=False))
            t=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
            t.start()
            try:
                deadline=time.monotonic()+10
                while not server.started and t.is_alive() and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertTrue(server.started)
                def request(path, body=None):
                    with closing(HTTPConnection("127.0.0.1",port,timeout=5)) as c:
                        c.request("GET" if body is None else "POST",path,
                                  None if body is None else json.dumps(body),
                                  {"Content-Type":"application/json"})
                        r=c.getresponse()
                        return r.status,json.loads(r.read())
                check(load(FIXTURE,True),request)
            finally:
                server.should_exit=True
                t.join(5)
                self.assertFalse(t.is_alive())
