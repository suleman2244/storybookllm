# FastAPI backend for StoryLLM — works on BOTH local Apple M4 (MPS + MLX)
# and free Linux CPU hosting (Hugging Face Spaces Docker, Render, Railway).

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from storyllm.generate import (
    generate_with_trace,
    inspect_attention,
    load_model_and_tokenizer,
)
from storyllm.tokenizer import StoryTokenizer

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CHECKPOINTS_DIR = ROOT / "checkpoints"
DEPLOY_DIR = ROOT / "deploy"
LOCAL_TOKENIZER_PATH = ROOT / "data" / "processed" / "tokenizer.json"
DEPLOY_TOKENIZER_PATH = DEPLOY_DIR / "tokenizer.json"
LORA_CONFIG_PATH = ROOT / "phase2_mlx_lora" / "lora_config.yaml"
LORA_ADAPTER_DIR = ROOT / "phase2_mlx_lora" / "adapters"
LORA_COMPARISON_PATH = ROOT / "artifacts" / "lora_comparison.json"
AGENT_DEMO_PATH = ROOT / "artifacts" / "agent_demo.json"

MLX_AVAILABLE = importlib.util.find_spec("mlx_lm") is not None

LORA_SYSTEM_PROMPT = (
    "You are StorySpark, a warm children's storyteller. Always respond with a short, "
    "imaginative story featuring a clear title line ('Title: ...') and a gentle closing "
    "line starting with 'Moral: '."
)

app = FastAPI(title="StoryLLM Chat Lab", version="0.3.0")

_state: Dict[str, Any] = {
    "checkpoint": None,
    "run_name": None,
    "model": None,
    "tokenizer": None,
    "meta": None,
    "device": None,
    "mlx_model_id": None,
    "mlx_base": None,
    "mlx_base_tok": None,
    "mlx_lora": None,
    "mlx_lora_tok": None,
    "mlx_coder_fn": None,
}


def resolve_tokenizer_path() -> Optional[Path]:
    if LOCAL_TOKENIZER_PATH.exists():
        return LOCAL_TOKENIZER_PATH
    if DEPLOY_TOKENIZER_PATH.exists():
        return DEPLOY_TOKENIZER_PATH
    return None


def load_lora_config() -> dict:
    if LORA_CONFIG_PATH.exists():
        return yaml.safe_load(LORA_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def load_lora_comparison() -> Optional[dict]:
    if LORA_COMPARISON_PATH.exists():
        try:
            return json.loads(LORA_COMPARISON_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def discover_checkpoints() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if CHECKPOINTS_DIR.exists():
        for run_dir in sorted(CHECKPOINTS_DIR.iterdir()):
            if not run_dir.is_dir():
                continue
            ckpt = run_dir / "best.pt" if (run_dir / "best.pt").exists() else run_dir / "latest.pt"
            if not ckpt.exists():
                continue
            metrics_path = run_dir / "metrics.json"
            metrics = None
            if metrics_path.exists():
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    metrics = None
            runs.append(
                {
                    "name": run_dir.name,
                    "checkpoint_path": str(ckpt),
                    "metrics_path": str(metrics_path) if metrics_path.exists() else None,
                    "best_val_loss": metrics.get("best_val_loss") if metrics else None,
                    "best_perplexity": metrics.get("best_perplexity") if metrics else None,
                    "params": metrics.get("param_breakdown", {}).get("total") if metrics else None,
                }
            )
    # Cloud fallback: slim weights-only checkpoint committed under deploy/
    if not runs and DEPLOY_DIR.exists():
        for ckpt in sorted(DEPLOY_DIR.glob("*.pt")):
            metrics_path = DEPLOY_DIR / "metrics.json"
            metrics = None
            if metrics_path.exists():
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    metrics = None
            runs.append(
                {
                    "name": ckpt.stem.replace("storygpt_", ""),
                    "checkpoint_path": str(ckpt),
                    "metrics_path": str(metrics_path) if metrics_path.exists() else None,
                    "best_val_loss": metrics.get("best_val_loss") if metrics else None,
                    "best_perplexity": metrics.get("best_perplexity") if metrics else None,
                    "params": metrics.get("param_breakdown", {}).get("total") if metrics else None,
                }
            )

    priority = {"medium": 0, "small": 1, "nano": 2}
    runs.sort(key=lambda r: (priority.get(r["name"], 99), r["name"]))
    return runs


def ensure_scratch_loaded(checkpoint_name: Optional[str] = None) -> None:
    tok_path = resolve_tokenizer_path()
    runs = discover_checkpoints()
    if not runs:
        if tok_path and _state["tokenizer"] is None:
            _state["tokenizer"] = StoryTokenizer.load(tok_path)
        return
    if not tok_path:
        return

    chosen = runs[0]
    if checkpoint_name:
        for r in runs:
            if r["name"] == checkpoint_name:
                chosen = r
                break
    if _state["checkpoint"] == chosen["checkpoint_path"] and _state["model"] is not None:
        return
    model, tokenizer, meta, dev = load_model_and_tokenizer(chosen["checkpoint_path"], tok_path)
    _state.update(
        {
            "checkpoint": chosen["checkpoint_path"],
            "run_name": chosen["name"],
            "model": model,
            "tokenizer": tokenizer,
            "meta": meta,
            "device": dev,
        }
    )


def _generate_mlx(model: Any, tokenizer: Any, messages: List[dict], max_tokens: int, temp: float) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    sampler = make_sampler(temp=max(0.0, float(temp)))
    return generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, sampler=sampler).strip()


def ensure_mlx_base() -> tuple[Any, Any]:
    if not MLX_AVAILABLE:
        raise HTTPException(status_code=501, detail="MLX requires Apple Silicon.")
    cfg = load_lora_config()
    model_id = cfg.get("model", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    if _state["mlx_base"] is None or _state["mlx_model_id"] != model_id:
        from mlx_lm import load

        model, tok = load(model_id)
        _state["mlx_model_id"] = model_id
        _state["mlx_base"] = model
        _state["mlx_base_tok"] = tok
    return _state["mlx_base"], _state["mlx_base_tok"]


def ensure_mlx_lora() -> tuple[Any, Any]:
    if not MLX_AVAILABLE:
        raise HTTPException(status_code=501, detail="MLX requires Apple Silicon.")
    if not (LORA_ADAPTER_DIR / "adapters.safetensors").exists():
        raise HTTPException(
            status_code=503,
            detail="LoRA adapter not trained yet. Run: uv run python phase2_mlx_lora/run_lora.py --mode train",
        )
    cfg = load_lora_config()
    model_id = cfg.get("model", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    if _state["mlx_lora"] is None:
        from mlx_lm import load

        model, tok = load(model_id, adapter_path=str(LORA_ADAPTER_DIR))
        _state["mlx_lora"] = model
        _state["mlx_lora_tok"] = tok
    return _state["mlx_lora"], _state["mlx_lora_tok"]


def ensure_mlx_coder():
    if not MLX_AVAILABLE:
        raise HTTPException(status_code=501, detail="MLX requires Apple Silicon.")
    if _state["mlx_coder_fn"] is None:
        from phase3_coding_agent.agent import make_mlx_chat_fn

        _state["mlx_coder_fn"] = make_mlx_chat_fn()
    return _state["mlx_coder_fn"]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    mode: Literal["scratch", "base", "lora", "compare", "agent"] = "agent"
    message: str = Field(..., min_length=1, max_length=1000)
    history: List[ChatMessage] = Field(default_factory=list)
    temperature: float = Field(default=0.75, ge=0.0, le=1.5)
    max_tokens: int = Field(default=180, ge=20, le=400)


class AttentionRequest(BaseModel):
    text: str = Field(default="Once upon a time, a little dog found a ball.", max_length=300)


class TokenizeRequest(BaseModel):
    text: str = Field(default="Once upon a time, a curious robot learned to read.", max_length=2000)


def _match_saved_comparison(message: str) -> Optional[dict]:
    comp = load_lora_comparison()
    if not comp or not comp.get("comparisons"):
        return None
    msg_low = message.lower()
    for item in comp["comparisons"]:
        prompt_low = item["prompt"].lower()
        for keyword in ("fox", "maya", "rainy", "leo", "cookie"):
            if keyword in msg_low and keyword in prompt_low:
                return item
    return comp["comparisons"][0]


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    runs = discover_checkpoints()
    cfg = load_lora_config()
    mlx_live = MLX_AVAILABLE and (LORA_ADAPTER_DIR / "adapters.safetensors").exists()
    return {
        "scratch_ready": len(runs) > 0,
        "active_run": runs[0]["name"] if runs else None,
        "scratch_params": runs[0]["params"] if runs else None,
        "scratch_val_loss": runs[0]["best_val_loss"] if runs else None,
        "scratch_ppl": runs[0]["best_perplexity"] if runs else None,
        "runs": runs,
        "mlx_live": mlx_live,
        "lora_ready": mlx_live,
        "lora_model": cfg.get("model", "mlx-community/Qwen2.5-0.5B-Instruct-4bit"),
        "lora_rank": cfg.get("lora_parameters", {}).get("rank", 8),
        "lora_iters": cfg.get("iters", 120),
        "lora_layers": cfg.get("num_layers", 12),
        "tokenizer_ready": resolve_tokenizer_path() is not None,
        "comparison_ready": LORA_COMPARISON_PATH.exists(),
        "runtime": "apple_mlx" if mlx_live else "cloud_cpu",
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()

    if req.mode == "scratch":
        ensure_scratch_loaded()
        if _state["model"] is None or _state["tokenizer"] is None:
            raise HTTPException(status_code=503, detail="No trained StoryGPT checkpoint found.")
        res = generate_with_trace(
            _state["model"],
            _state["tokenizer"],
            prompt=req.message.strip(),
            max_new_tokens=min(req.max_tokens, 160),
            temperature=req.temperature,
            top_k=40,
            top_p=0.92,
            device=_state["device"],
        )
        return {
            "mode": "scratch",
            "reply": res["full_text"],
            "generated_only": res["generated_text"],
            "elapsed": round(time.perf_counter() - t0, 2),
            "tokens": res["generated_tokens"],
            "trace": res["trace"],
            "prompt": res["prompt"],
        }

    if req.mode == "agent":
        if not MLX_AVAILABLE:
            if AGENT_DEMO_PATH.exists():
                demo = json.loads(AGENT_DEMO_PATH.read_text(encoding="utf-8"))
                demo["mode"] = "agent"
                demo["recorded"] = True
                demo["reply"] = demo.get("summary", "")
                return demo
            raise HTTPException(status_code=501, detail="Coding Agent MLX runs on Apple Silicon.")
        from phase3_coding_agent.agent import CodingAgent

        chat_fn = ensure_mlx_coder()
        agent = CodingAgent(chat_fn=chat_fn, max_steps=8)
        res = agent.run(req.message.strip())
        return {
            "mode": "agent",
            "reply": res["summary"],
            "tests_passed": res["tests_passed"],
            "steps": res["steps"],
            "files": res["files"],
            "elapsed": res["elapsed"],
        }

    # On Linux CPU cloud hosting (no Apple Metal), gracefully serve saved real M4 MLX results
    if not MLX_AVAILABLE:
        saved = _match_saved_comparison(req.message)
        if not saved:
            raise HTTPException(
                status_code=501,
                detail="Live MLX runs on Apple Silicon. Switch to 'From Scratch' for live CPU inference!",
            )
        if req.mode == "compare":
            return {
                "mode": "compare",
                "recorded": True,
                "note": f"Recorded Apple M4 MLX output for: {saved['prompt']}",
                "base_reply": saved["base_output"],
                "lora_reply": saved["lora_output"],
                "elapsed": 0.0,
            }
        reply = saved["lora_output"] if req.mode == "lora" else saved["base_output"]
        return {
            "mode": req.mode,
            "recorded": True,
            "note": f"Recorded Apple M4 MLX output for: {saved['prompt']}",
            "reply": reply,
            "elapsed": 0.0,
        }

    recent = [{"role": m.role, "content": m.content} for m in req.history[-4:]]
    user_turn = [{"role": "user", "content": req.message.strip()}]

    if req.mode == "base":
        base_m, base_t = ensure_mlx_base()
        reply = _generate_mlx(base_m, base_t, recent + user_turn, req.max_tokens, req.temperature)
        return {"mode": "base", "reply": reply, "elapsed": round(time.perf_counter() - t0, 2)}

    if req.mode == "lora":
        lora_m, lora_t = ensure_mlx_lora()
        messages = [{"role": "system", "content": LORA_SYSTEM_PROMPT}] + recent + user_turn
        reply = _generate_mlx(lora_m, lora_t, messages, req.max_tokens, req.temperature)
        return {"mode": "lora", "reply": reply, "elapsed": round(time.perf_counter() - t0, 2)}

    base_m, base_t = ensure_mlx_base()
    lora_m, lora_t = ensure_mlx_lora()
    base_reply = _generate_mlx(base_m, base_t, user_turn, req.max_tokens, req.temperature)
    lora_reply = _generate_mlx(
        lora_m,
        lora_t,
        [{"role": "system", "content": LORA_SYSTEM_PROMPT}] + user_turn,
        req.max_tokens,
        req.temperature,
    )
    return {
        "mode": "compare",
        "base_reply": base_reply,
        "lora_reply": lora_reply,
        "elapsed": round(time.perf_counter() - t0, 2),
    }


@app.get("/api/metrics")
def api_metrics() -> Dict[str, Any]:
    runs = discover_checkpoints()
    if not runs or not runs[0]["metrics_path"]:
        raise HTTPException(status_code=404, detail="No metrics found yet.")
    return json.loads(Path(runs[0]["metrics_path"]).read_text(encoding="utf-8"))


@app.post("/api/attention")
def api_attention(req: AttentionRequest) -> Dict[str, Any]:
    ensure_scratch_loaded()
    if _state["model"] is None or _state["tokenizer"] is None:
        raise HTTPException(status_code=503, detail="No trained StoryGPT checkpoint found.")
    return inspect_attention(_state["model"], _state["tokenizer"], text=req.text, device=_state["device"])


@app.post("/api/tokenize")
def api_tokenize(req: TokenizeRequest) -> Dict[str, Any]:
    ensure_scratch_loaded()
    if _state["tokenizer"] is None:
        raise HTTPException(status_code=503, detail="Tokenizer not ready yet.")
    tokens = _state["tokenizer"].inspect(req.text)
    return {
        "vocab_size": _state["tokenizer"].vocab_size,
        "token_count": len(tokens),
        "char_count": len(req.text),
        "chars_per_token": round(len(req.text) / max(1, len(tokens)), 2),
        "tokens": tokens,
    }


@app.get("/api/lora")
def api_lora() -> Dict[str, Any]:
    return {
        "config": load_lora_config(),
        "mlx_live": MLX_AVAILABLE and (LORA_ADAPTER_DIR / "adapters.safetensors").exists(),
        "comparison": load_lora_comparison(),
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
