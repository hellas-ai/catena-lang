"""Checkpoint packing follows models/Qwen3/Config.lean, with no transposition."""
import json
import math
import time
from pathlib import Path
from ..sampling import sample


def tensors():
    yield "model.embed_tokens.weight", (151936, 1024)
    for layer in range(28):
        prefix = f"model.layers.{layer}."
        for name, shape in [
            ("input_layernorm.weight", (1024,)),
            ("self_attn.q_proj.weight", (2048, 1024)),
            ("self_attn.k_proj.weight", (1024, 1024)),
            ("self_attn.v_proj.weight", (1024, 1024)),
            ("self_attn.o_proj.weight", (1024, 2048)),
            ("self_attn.q_norm.weight", (128,)),
            ("self_attn.k_norm.weight", (128,)),
            ("post_attention_layernorm.weight", (1024,)),
            ("mlp.gate_proj.weight", (3072, 1024)),
            ("mlp.up_proj.weight", (3072, 1024)),
            ("mlp.down_proj.weight", (1024, 3072)),
        ]:
            yield prefix + name, shape
    yield "model.norm.weight", (1024,)


def convert(checkpoint, destination):
    import torch
    from safetensors import safe_open
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    expected = dict(model_type="qwen3", hidden_size=1024, intermediate_size=3072,
                    num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                    head_dim=128, vocab_size=151936, tie_word_embeddings=True,
                    rms_norm_eps=1e-6, rope_theta=1000000, hidden_act="silu",
                    max_position_embeddings=40960)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"checkpoint {key}: expected {value}, got {config.get(key)}")
    if config.get("rope_scaling") or config.get("attention_bias", False) or config.get("use_sliding_window", False):
        raise ValueError("scaled RoPE, attention bias, and sliding-window attention are unsupported")
    files = sorted(checkpoint.glob("*.safetensors"))
    index = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                if name in index:
                    raise ValueError(f"duplicate tensor: {name}")
                index[name] = file
    offsets = []
    with open(destination, "xb") as out:
        for name, shape in tensors():
            if name not in index:
                raise ValueError(f"missing tensor: {name}")
            with safe_open(index[name], framework="pt", device="cpu") as weights:
                tensor = weights.get_tensor(name)
                if tuple(tensor.shape) != shape:
                    raise ValueError(f"unexpected shape for {name}: {tuple(tensor.shape)}")
                offsets.append(dict(name=name, shape=shape, byte_offset=out.tell()))
                tensor.to(torch.float32).contiguous().numpy().astype("<f4", copy=False).tofile(out)
    return offsets


def tokenize(checkpoint, prompt, raw=False, thinking=False):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if raw:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=thinking)
    generation = Path(checkpoint) / "generation_config.json"
    config = json.loads(generation.read_text()) if generation.exists() else {}
    eos = config.get("eos_token_id", tokenizer.eos_token_id)
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    return tokenizer, ids, eos


def execute_tokens(request, catena, session_factory, cache):
    import numpy as np
    started = time.perf_counter()
    model = request["model"]
    tokens = list(request["tokens"])
    limit = request["max_new_tokens"] if request["operation"] == "generate" else 1
    if not tokens or any(type(t) is not int or not 0 <= t < model["vocabulary_size"] for t in tokens):
        raise ValueError("invalid or empty prompt tokens")
    if limit < 1 or len(tokens) + limit - 1 > model["max_positions"]:
        raise ValueError("requested forwards exceed the model context limit")
    if not math.isfinite(request["temperature"]) or request["temperature"] < 0 or not 0 < request["top_p"] <= 1:
        raise ValueError("invalid sampling parameters")
    weights = Path(request["weights"])
    if weights.stat().st_size != model["weight_bytes"]:
        raise ValueError("weight byte length does not match model")
    output = Path(request["output"])
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(request["seed"])
    generated, steps = [], []
    session = session_factory(catena, request["module"], request["device"], cache / "native")
    reason = "length" if request["operation"] == "generate" else "forward"
    try:
        upload = session.request(op="upload", id="weights", file=str(weights.resolve()))
        for step in range(limit):
            n = len(tokens)
            input_file = output / f"tokens-{step}.bin"
            np.asarray(tokens, dtype="<u4").tofile(input_file)
            setup = time.perf_counter()
            session.request(op="upload", id="tokens", file=str(input_file.resolve()))
            session.request(op="allocate", id="workspace", bytes=4*n*model["workspace_words_per_token"])
            session.request(op="allocate", id="logits", bytes=4*n*model["vocabulary_size"])
            allocation_seconds = time.perf_counter() - setup
            call = session.request(op="call", entry=request["entry"], inputs=[
                {"mem": name} for name in ("weights", "tokens", "workspace", "logits")
            ] + [{"u64": n}], outputs=[None, "weights", "tokens", "workspace", "logits"])
            status = call["result"]["values"][0]["u64"]
            if status != 0:
                raise RuntimeError(f"model returned status {status}")
            logits_file = output / f"logits-{step}.f32"
            transfer = session.request(op="download", id="logits", file=str(logits_file.resolve()),
                offset=4*(n-1)*model["vocabulary_size"], length=4*model["vocabulary_size"])
            token = sample(np.fromfile(logits_file, dtype="<f4"), request["temperature"], request["top_p"], rng)
            steps.append(dict(prefix_tokens=n, forward_seconds=call["seconds"],
                              allocation_seconds=allocation_seconds, download_seconds=transfer["seconds"]))
            for name in ("tokens", "workspace", "logits"):
                session.request(op="drop", id=name)
            input_file.unlink()
            generated.append(token)
            tokens.append(token)
            if request["operation"] == "generate":
                logits_file.unlink()
                if token in request["eos_token_ids"]:
                    reason = "eos"
                    break
    finally:
        code = session.close()
    if code != 0:
        raise RuntimeError(f"runtime session exited with status {code}")
    result = dict(status="completed", operation=request["operation"], generated_token_ids=generated,
                  stop_reason=reason, seed=request["seed"], steps=steps,
                  timings=dict(compile_load_seconds=session.ready["compile_load_seconds"],
                               weight_upload_seconds=upload["seconds"], execution_seconds=time.perf_counter()-started))
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


OPERATIONS = frozenset({"forward", "generate"})
CHECKPOINT_PATTERNS = ("*.json", "*.safetensors", "*.jinja", "*.txt")


def prepare(source, destination, manifest):
    """Produce a self-contained bundle; the shared cache handles its integrity."""
    import shutil
    offsets = convert(source, destination / "weights.f32")
    size = (destination / "weights.f32").stat().st_size
    if size != manifest["weight_bytes"]:
        raise ValueError(f"packed weight length {size} differs from ABI")
    for file in source.iterdir():
        if file.suffix in (".json", ".txt", ".jinja"):
            shutil.copyfile(file, destination / file.name)
    return {"dtype": "float32-le", "tensors": offsets}


def estimate_memory(manifest, request):
    # Before downloading a tokenizer, UTF-8 bytes plus template allowance give a
    # conservative estimate. The real token count is validated after encoding.
    count = min(manifest["max_positions"], len(request["prompt"].encode()) + 256 + request["max_new_tokens"])
    return manifest["weight_bytes"] + 4*count*(1+manifest["workspace_words_per_token"]+manifest["vocabulary_size"])


def execute(request, prepared, catena, session_factory, cache):
    options = request.get("model_options", {})
    if set(options) - {"thinking"}:
        raise ValueError("unsupported Qwen option; supported: thinking")
    if "thinking" in options and not isinstance(options["thinking"], bool):
        raise ValueError("thinking must be a boolean")
    tokenizer, tokens, eos = tokenize(prepared, request["prompt"], request["raw"], options.get("thinking", False))
    if len(request["entries"]) != 1:
        raise ValueError("Qwen expects one forward entry")
    invocation = dict(request, entry=request["entries"][0], tokens=tokens, eos_token_ids=eos, weights=str(prepared / "weights.f32"))
    result = execute_tokens(invocation, catena, session_factory, cache)
    result["text"] = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True)
    result["prompt_tokens"] = len(tokens)
    return result
