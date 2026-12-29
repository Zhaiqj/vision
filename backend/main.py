"""VISION 只读模型目录。"""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

MODELS = Path(__file__).resolve().parents[1] / "models"


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, str_min_length=1)


class Source(StrictModel):
    model_id: str
    url: str = Field(pattern=r"^https://[^/\s]+")


class Decoder(StrictModel):
    num_hidden_layers: PositiveInt
    hidden_size: PositiveInt
    num_attention_heads: PositiveInt


class GPT3(Decoder):
    model_type: Literal["gpt3"]
    head_dim: PositiveInt


class Grouped(Decoder):
    num_key_value_heads: PositiveInt
    intermediate_size: PositiveInt

    @model_validator(mode="after")
    def check_groups(self):
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads 必须是 num_key_value_heads 的整数倍")
        return self


class Llama(Grouped):
    model_type: Literal["llama"]


class QwenConfig(Grouped):
    model_type: Literal["qwen3"]
    head_dim: PositiveInt
    hidden_act: str
    rms_norm_eps: PositiveFloat
    rope_theta: PositiveInt
    vocab_size: PositiveInt
    tie_word_embeddings: bool


class Hybrid(Grouped):
    model_type: Literal["qwen3_5_text"]
    full_attention_interval: PositiveInt
    linear_num_key_heads: PositiveInt
    linear_num_value_heads: PositiveInt


class Experts(Decoder):
    num_key_value_heads: PositiveInt
    n_routed_experts: PositiveInt
    n_shared_experts: PositiveInt
    num_experts_per_tok: PositiveInt

    @model_validator(mode="after")
    def check_experts(self):
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError("每次选择的专家数超过专家池")
        return self


class Latent(Experts):
    model_type: Literal["glm_moe_dsa", "kimi_k2"]
    first_k_dense_replace: PositiveInt
    intermediate_size: PositiveInt
    kv_lora_rank: PositiveInt


class Compressed(Experts):
    model_type: Literal["deepseek_v4"]
    num_hash_layers: PositiveInt
    num_nextn_predict_layers: PositiveInt
    compress_ratios: list[Literal[0, 4, 128]]

    @model_validator(mode="after")
    def check_schedule(self):
        if len(self.compress_ratios) != self.num_hidden_layers + self.num_nextn_predict_layers:
            raise ValueError("compress_ratios 长度与主干及预测层数不匹配")
        return self


class Summary(StrictModel):
    id: str = Field(pattern="^[a-z0-9-]+$")
    name: str


class Snapshot(Summary):
    schema_version: Literal[1]
    source: Source
    config: GPT3 | Llama | QwenConfig | Hybrid | Latent | Compressed = Field(
        discriminator="model_type"
    )


def load_models(directory: Path) -> dict[str, Snapshot]:
    index = {}
    paths = {}
    for path in sorted(directory.glob("*/model.json")):
        try:
            model = Snapshot.model_validate_json(path.read_bytes())
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"{path}: {exc}") from exc
        if model.id in paths:
            raise RuntimeError(f"{path}: 重复 id {model.id}，已出现在 {paths[model.id]}")
        paths[model.id] = path
        index[model.id] = model

    if not index:
        raise RuntimeError(f"{directory}: 未找到 */model.json")
    for key, path in paths.items():
        if path.parent.name != key:
            raise RuntimeError(f"{path}: 目录名与 id {key} 不一致")
    return index


def create_app(directory: Path = MODELS) -> FastAPI:
    models = load_models(directory)
    app = FastAPI(title="VISION 模型服务")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    def catalog() -> list[Summary]:
        return [Summary(id=key, name=models[key].name) for key in sorted(models)]

    @app.get("/api/models/{model_id}")
    def detail(model_id: str) -> Snapshot:
        if model_id not in models:
            raise HTTPException(status_code=404, detail="Model not found")
        return models[model_id]

    return app


app = create_app()
