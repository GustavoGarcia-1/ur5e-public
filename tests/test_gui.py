import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from urcell.config import load_config
from urcell.gui import Server


@pytest.fixture
def server(write_config):
    srv = Server(load_config(write_config()), sim=True, port=0)    # nothing connects until serve()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def call(srv, path, body=None, token=None, host=None):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST")
    if token:
        req.add_header("X-Token", token)
    if host:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_page_carries_token_and_state(server):
    code, page = call(server, "/")
    assert code == 200
    assert re.search(rb'const TOKEN = "([^"]+)"', page).group(1).decode() == server.token
    initial = json.loads(re.search(rb"const INITIAL = (.*);\n", page).group(1))
    assert [a["name"] for a in initial["arms"]] == ["arm1", "arm2"] and initial["sim"] is True


def test_commands_need_the_token_and_a_local_host(server):
    assert call(server, "/api/stop_all", {})[0] == 403
    assert call(server, "/api/stop_all", {}, token="wrong")[0] == 403
    assert call(server, "/api/state", host="evil.example")[0] == 403              # DNS rebinding
    assert call(server, "/api/stop_all", {}, token=server.token, host="evil.example")[0] == 403
    code, body = call(server, "/api/stop_all", {}, token=server.token)
    assert code == 200 and json.loads(body)["ok"]


def test_commands_are_validated(server):
    def post(path, body):
        return json.loads(call(server, path, body, token=server.token)[1])
    assert "not connected" in post("/api/arm/arm1/jog_joint", {"joint": 5, "deg": 5})["error"]
    assert "up to 15 deg" in post("/api/arm/arm1/jog_joint", {"joint": 5, "deg": 40})["error"]
    assert "up to 100 mm" in post("/api/arm/arm1/jog_cart", {"axis": "z", "mm": -500})["error"]
    assert "unknown command" in post("/api/arm/arm1/self_destruct", {})["error"]
    assert "5..100" in post("/api/speed", {"fraction": 3})["error"]
    assert post("/api/speed", {"fraction": 0.5})["ok"] and server.speed == 0.5
    assert "not connected" in post("/api/arm/arm1/record", {"name": "teach1"})["error"]
    assert "letters, digits" in post("/api/arm/arm1/record", {"name": "../etc"})["error"]
    assert "not recording" in post("/api/arm/arm1/record_stop", {})["error"]
    assert "has no motion" in post("/api/arm/arm1/play", {"name": "no-such-motion"})["error"]
    assert server.panels["arm1"].recording is None and server.panels["arm1"].playing is None
    assert "handover" in server.state()["sequences"] and server.state()["seq"] is None
    assert "not connected" in post("/api/seq/check", {"name": "handover"})["error"]
    assert "not connected" in post("/api/seq/run", {"name": "handover"})["error"]
    assert "no sequence 'nope'" in post("/api/seq/run", {"name": "nope"})["error"]
    assert "no sequence is running" in post("/api/seq/next", {})["error"]
    assert call(server, "/api/arm/arm1/jog_joint", {"joint": 5}, token=server.token)[0] == 400
    assert call(server, "/api/arm/nope/stop", {}, token=server.token)[0] == 404
