"""Check the local API and CLI in memory with a deterministic test double."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gaplens import cli, server

ROOT = Path(__file__).resolve().parents[1]


class Offline:
    device = "cpu"

    def __init__(self, *args):
        pass

    def predict(self, items):
        return [dict(prompt_input=item.text, model="test") for item in items]


def test_commands(monkeypatch, capsys):
    monkeypatch.setattr(cli, "Predictor", Offline)
    assert cli.main(["predict", "Ti2O4", "--gga", "1.5", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["prompt_input"] == "O2Ti | GGA 1.50 eV"
    assert cli.main(["batch", str(ROOT / "examples/materials.csv")]) == 0
    batch = json.loads(capsys.readouterr().out)
    assert len(batch) == 5
    assert batch[0]["prompt_input"] == "BiFeO3"
    assert batch[1]["prompt_input"] == "BiFeO3 | GGA 0.66 eV"


def http(method, path, body=b"", host="127.0.0.1:8765", origin="", mime="application/json"):
    response = io.BytesIO()
    header = (
        f"{method} {path} HTTP/1.0\r\nHost: {host}\r\nOrigin: {origin}\r\n"
        f"Content-Type: {mime}\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()

    class Memory(server.handler(ROOT / "docs", Offline())):
        def setup(self):
            self.rfile = io.BytesIO(header + body)
            self.wfile = response

        def finish(self):
            pass

    Memory(None, ("127.0.0.1", 0), SimpleNamespace(server_port=8765))
    status, data = response.getvalue().split(b"\r\n\r\n", 1)
    return int(status.split()[1]), data


def test_local_service():
    assert http("GET", "/")[1] == (ROOT / "docs/index.html").read_bytes()
    assert http("GET", "/api/status") == (200, b'{"app": "gaplens", "device": "cpu"}')
    assert http("GET", "/scratch/log")[0] == 404
    assert http("GET", "/api/status", host="unknown.example")[0] == 403
    code, body = http(
        "POST", "/api/predict", b'{"formula":"BiFeO3","gga":2.26}', origin="http://127.0.0.1:8765"
    )
    assert code == 200 and json.loads(body)["prompt_input"] == "BiFeO3 | GGA 2.26 eV"


@pytest.mark.parametrize(
    ("data", "options", "status"),
    [
        (b'{"formula":"Fe0.95O"}', {}, 400),
        (b'{"formula":"BiFeO3","hse":3}', {}, 400),
        (b'{"formula":"Li"}', {"origin": "http://example.org"}, 403),
        (b"{}", {"mime": "text/plain"}, 415),
        (b"x" * 2049, {}, 400),
        (b"[]", {}, 400),
    ],
)
def test_local_service_bad_inputs(data, options, status):
    assert http("POST", "/api/predict", data, **options)[0] == status


def test_local_visual_assets():
    assert http("GET", "/locale.js?lang=zh") == (200, (ROOT / "docs/locale.js").read_bytes())
    for lang in ("en", "zh"):
        for theme in ("day", "night"):
            path = f"/assets/structure-{lang}-{theme}.webp"
            status, data = http("GET", path)
            assert status == 200 and data[8:12] == b"WEBP"
            assert data == (ROOT / "docs" / path.lstrip("/")).read_bytes()
    assert http("GET", "/assets/other.webp")[0] == 404
