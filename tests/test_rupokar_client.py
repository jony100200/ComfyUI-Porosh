"""Local HTTP contract checks, no model loads."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import threading
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.rupokar_client import RupokarClient, RupokarError, job, JOBS


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/rupokar/v1/status":
            self.reply(200, {"contract":"rupokar.job/1"})
        elif self.path == JOBS+"/test-1":
            self.reply(200, {"id":"test-1","status":"completed","result":{"outputs":[]}})
        elif self.path == JOBS+"/redirect":
            self.send_response(302)
            self.send_header("Location","http://example.com")
            self.end_headers()
        else:
            self.reply(404, {"error":"no job"})

    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == JOBS:
            self.server.received=data
            self.reply(202, {"id":"test-1","status":"queued","poll_url":"http://example.com"})
        else:
            self.reply(200, {"id":"test-1","status":"cancelled"})

    def reply(self, status, data):
        body=json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.server=HTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.client=RupokarClient(f"http://127.0.0.1:{self.server.server_port}")
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def test_roundtrip(self):
        self.assertEqual(self.client.status()["contract"],"rupokar.job/1")
        request=job("t2v","triprism",{"prompt":"A comic gym scene","width":384})
        identifier=self.client.submit(request)
        self.assertEqual(self.server.received,request)
        self.assertEqual(self.client.poll(identifier)["status"],"completed")
        self.assertEqual(self.client.cancel(identifier)["status"],"cancelled")

    def test_refusals(self):
        for endpoint in ("http://example.com:1234","http://192.0.2.10:1234","http://127.0.0.1:1234/a","http://user@127.0.0.1:1234"):
            with self.assertRaises(ValueError):RupokarClient(endpoint)
        for name in ("../x","a/b",""):
            with self.assertRaises(ValueError):job("t2v",name,{})
        with self.assertRaises(ValueError):self.client.poll("../x")
        with self.assertRaisesRegex(RupokarError,"404"):self.client.poll("missing")
        with self.assertRaisesRegex(RupokarError,"302"):self.client.poll("redirect")
        with self.assertRaises(ValueError):self.client.submit(job("t2v","r",{"seed":float("nan")}))


class HostSmoke(unittest.TestCase):
    @unittest.skipUnless(__import__("os").environ.get("POROSH_TEST_RUPOKAR"),"optional actual host")
    def test_actual_host_without_model(self):
        import os, socket, subprocess, tempfile, time
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/"rupokar.toml"
            config.write_text('models = []\nrecipes = "recipes"\noutput = "output"\n',encoding="utf-8")
            (root/"recipes").mkdir()
            (root/"output").mkdir()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0))
                port=sock.getsockname()[1]
            client=RupokarClient(f"http://127.0.0.1:{port}",timeout=2)
            proc=subprocess.Popen([os.environ["POROSH_TEST_RUPOKAR"],"--config",str(config),
                "serve","--listen","127.0.0.1","--port",str(port)],
                cwd=tmp,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                for _ in range(40):
                    self.assertIsNone(proc.poll(),"Host exited before readiness")
                    try:
                        state=client.status()
                        break
                    except RupokarError:
                        time.sleep(.1)
                else:self.fail("Host not ready")
                self.assertIsNone(state["engine"])
                self.assertEqual(state["queued"],0)
                with self.assertRaisesRegex(RupokarError,"400"):
                    client.submit({"contract":"rupokar.job/999"})
                with self.assertRaisesRegex(RupokarError,"404"):
                    client.poll("unknown-job")
                self.assertEqual(client.status()["queued"],0)
            finally:
                proc.terminate()
                proc.wait(timeout=10)
