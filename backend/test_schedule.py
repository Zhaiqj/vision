import json
import pytest
from backend.main import MODELS, load_models, Snapshot
from pydantic import ValidationError


def test_boundaries():
    models = load_models(MODELS)
    q = models["qwen4-35b-a3b"].config
    assert q.schedule == (["DeltaNet"] * 3 + ["QSA"]) * 10
    assert (q.indexer_budget, q.indexer_compress_ratio, q.indexer_n_heads, q.indexer_kv_heads) == (2048, 4, 4, 1)
    assert q.linear_key_head_dim == q.linear_value_head_dim == q.indexer_head_dim == 128
    glm = models["glm-54"].config
    assert (glm.loop_prelude_layers, glm.loop_layers, glm.loop_cycles, glm.loop_coda_layers) == (26, 28, 2, 24)
    assert models["deepseek-v41-flash"].config.encoder_layers == 20
    assert models["kimi-k3"].config.schedule.count("KDA") == 69
    assert models["mimo-v25"].config.schedule.count("Global") == 9
    assert models["minimax-m3"].config.first_k_dense_replace == 3


@pytest.mark.parametrize("field,value", [("indexer_budget", 2), ("linear_key_head_dim", None)])
def test_bad_attention(field, value):
    data = json.loads((MODELS / "qwen4-35b-a3b/model.json").read_bytes())
    data["config"][field] = value
    with pytest.raises(ValidationError):
        Snapshot.model_validate(data)


@pytest.mark.parametrize("bad", ["length", "kind", "topk", "loop"])
def test_invalid_layout(bad):
    data = json.loads((MODELS / "glm-54/model.json").read_bytes())
    c = data["config"]
    if bad == "length":
        c["schedule"].pop()
    elif bad == "kind":
        c["schedule"][0] = "KDA"
    elif bad == "topk":
        c["num_experts_per_tok"] = 999
    else:
        c["loop_layers"] += 1
    with pytest.raises(ValidationError):
        Snapshot.model_validate(data)
