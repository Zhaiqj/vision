import json

import pytest
from fastapi.testclient import TestClient

from backend.main import MODELS, app, create_app


def test_api():
    client = TestClient(app)
    assert client.get("/api/health").json() == {"status": "ok"}
    samples = [json.loads(p.read_text()) for p in MODELS.glob("*/model.json")]
    expected = [{"id": m["id"], "name": m["name"]} for m in samples]
    assert client.get("/api/models").json() == sorted(expected, key=lambda m: m["id"])
    for sample in samples:
        assert client.get("/api/models/" + sample["id"]).json() == sample
    for key in ("missing", "model.json", "LICENSE"):
        response = client.get("/api/models/" + key)
        assert response.status_code == 404
        assert response.json() == {"detail": "Model not found"}


@pytest.mark.parametrize("error", ["重复 id", "hidden_size", "num_key_value_heads", "json_invalid"])
def test_invalid(tmp_path, error):
    path = tmp_path / "qwen3-8b" / "model.json"
    path.parent.mkdir()
    sample = json.loads((MODELS / "qwen3-8b/model.json").read_text())
    if error == "重复 id":
        other = tmp_path / "copy" / "model.json"
        other.parent.mkdir()
        other.write_text(json.dumps(sample))
    elif error == "hidden_size":
        del sample["config"][error]
    elif error == "num_key_value_heads":
        sample["config"][error] = 7
    path.write_text("{" if error == "json_invalid" else json.dumps(sample))
    with pytest.raises(RuntimeError, match=error) as exc:
        create_app(tmp_path)
    assert str(path) in str(exc.value)
