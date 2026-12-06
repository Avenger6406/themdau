from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from themdau.api import create_app
from themdau.restorer import Restorer, Vocabulary


@pytest.fixture
def client() -> Iterator[TestClient]:
    inputs = ["<pad>", "<unk>", "san", "sang", "khoi", "dong", "ma"]
    forms = [[], [], ["sẵn"], ["sàng"], ["khởi"], ["động"], ["mà", "ma"]]
    vocab = Vocabulary(inputs, forms, 48, {w: i for i, w in enumerate(inputs)})
    restorer = Restorer(vocab, lambda ids: np.tile([0.7, 0.3] + [0] * 14, (len(ids), 1)))
    with TestClient(create_app(restorer, rate_limit=5)) as c:
        yield c


def test_restore_returns_text_and_every_piece(client: TestClient) -> None:
    r = client.post("/api/restore", json={"text": "San sang, ma!"})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Sẵn sàng, mà!"
    assert "".join(p["original"] for p in body["pieces"]) == "San sang, ma!"
    ma = body["pieces"][-2]
    assert ma["confidence"] == 0.7 and ma["alternatives"][1] == ["ma", 0.3]


def test_teencode_is_on_unless_turned_off(client: TestClient) -> None:
    on = client.post("/api/restore", json={"text": "ko ma"}).json()
    assert on["text"] == "không mà" and on["pieces"][0]["teencode"] is True
    off = client.post("/api/restore", json={"text": "ko ma", "teencode": False}).json()
    assert off["text"] == "ko mà" and off["pieces"][0]["teencode"] is False


def test_long_input_is_refused(client: TestClient) -> None:
    assert client.post("/api/restore", json={"text": "a" * 5001}).status_code == 422


def test_rate_limit(client: TestClient) -> None:
    codes = [client.post("/api/restore", json={"text": "ma"}).status_code for _ in range(6)]
    assert codes[-1] == 429


def test_health_security_headers_and_page(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200
    page = client.get("/")
    assert page.status_code == 200 and "ThêmDấu" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"
    assert client.get("/api/model").json()["version"]
