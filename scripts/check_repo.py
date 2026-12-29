"""Offline checks for VISION documentation and model snapshots."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_links():
    docs = sorted(ROOT.glob("*.md"))
    for folder in ("docs", "models"):
        docs.extend(sorted((ROOT / folder).rglob("*.md")))
    for doc in docs:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#", "mailto:")):
                continue
            target = (doc.parent / link.split("#")[0]).resolve()
            require(target.is_relative_to(ROOT) and target.exists(), f"{doc}: {link}")
    return len(docs)


def check_models():
    models = {}
    for path in sorted((ROOT / "models").glob("*/model.json")):
        model = json.loads(path.read_text(encoding="utf-8"))
        key = model["id"]
        require(key == path.parent.name and re.fullmatch(r"[a-z0-9-]+", key), path)
        require(model["schema_version"] == 1 and model["name"], path)
        require(model["source"]["url"].startswith("https://"), path)
        require(key not in models, f"Duplicate model: {key}")
        models[key] = model["config"]
    qwen = models["qwen3-8b"]
    expected = {
        "num_hidden_layers": 36, "hidden_size": 4096, "head_dim": 128,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 12288, "vocab_size": 151936,
    }
    for field, value in expected.items():
        require(type(qwen[field]) is int and qwen[field] == value,
                f"qwen3-8b: expected {field}={value}")
    return len(models)


if __name__ == "__main__":
    print(f"OK: {check_links()} Markdown files, {check_models()} model snapshots")
