"""Checkpoint -> int8 ONNX model for the browser demo (math-lm-web), written node by node (no tracing).

    python -m mathlm.inference.export_onnx mathlm/inference/web_models.json web/models [--repo REPO_OR_DIR] [--only ID ...]
    needs: pip install onnx

Exports every model of the list that is missing or older than its checkpoint (or this script), copies the tokenizer and writes
models.json. An entry's `run` is a folder of the model repository ("." = its root), `model` a model elsewhere on Hugging Face.
Upload the output folder as it is to a Hugging Face repo, or keep it for local development of the web demo.
Inputs : input_ids int64 [1, q], total int32 [] (cached + new tokens), past_key_i / past_value_i float [1, 3, past, 64]
Outputs: next int64 [1] (the greedy token), present_key_i / present_value_i
The token embedding and the output layer share one tensor, as in the model, so the file has every weight once. Weights have
one scale per output column; activations are quantised on the fly, per token. Block formats (MatMulNBits, 8 and 4 bits) were tried:
7 times slower in the browser's WASM runtime (4 against 28 tokens/s on one thread).
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

MS, MAXLEN = "com.microsoft", 1024
REPO = "Yash03813/SmolLM2-135M-GSM8K"


class Graph:
    def __init__(self):
        self.nodes, self.inits, self.n, self.done = [], [], 0, {}
        self.last, self.tiny = self.const("last_axis", np.array([-1])), self.const("tiny", np.array(1e-8, np.float32))

    def const(self, name, a):
        self.inits.append(nh.from_array(np.ascontiguousarray(a), name))
        return name

    def op(self, kind, inputs, outputs = 1, domain = "", **attrs):
        self.n += 1
        outs = [f"{kind}_{self.n}_{i}" for i in range(outputs)] if isinstance(outputs, int) else outputs
        self.nodes.append(h.make_node(kind, inputs, outs, name = f"{kind}_{self.n}", domain = domain, **attrs))
        return outs[0] if len(outs) == 1 else outs

    def weight(self, name, w):
        """w [out, in] -> int8 tensor [in, out] and one scale per output"""
        s = np.maximum(np.abs(w).max(1), 1e-8) / 127
        q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
        return self.const(name + "_q", q.T), self.const(name + "_s", s.astype(np.float32))

    def linear(self, x, weight):
        q, s, z = self.quantized(x)
        y = self.op("Cast", [self.op("MatMulInteger", [q, weight[0], z])], to = T.FLOAT)
        return self.op("Mul", [y, self.op("Mul", [s, weight[1]])])

    def quantized(self, x):
        """Activations -> uint8. Every token is first divided by its own largest value: some tokens have values far larger
        than the rest, and one scale for the whole prompt would cost several points of accuracy."""
        if x not in self.done:                                       # q, k, v (and gate, up) read the same input
            peak = self.op("Max", [self.op("ReduceMax", [self.op("Abs", [x]), self.last], keepdims = 1), self.tiny])
            q, s, z = self.op("DynamicQuantizeLinear", [self.op("Div", [x, peak])], 3)
            self.done[x] = q, self.op("Mul", [s, peak]), z
        return self.done[x]

    def embed(self, ids, weight):
        """rows of the [vocab, dim] matrix that `weight` stored -> [1, q, dim]"""
        y = self.op("Transpose", [self.op("Gather", [weight[0], ids], axis = 1)], perm = [1, 2, 0])
        s = self.op("Unsqueeze", [self.op("Gather", [weight[1], ids]), self.const("axis2", np.array([2]))])
        return self.op("Mul", [self.op("Cast", [y], to = T.FLOAT), s])


def export(ckpt, out):
    from transformers import AutoConfig, AutoModelForCausalLM
    c = AutoConfig.from_pretrained(ckpt)
    assert not getattr(c, "loop", None), "looped checkpoints are not supported"
    sd = AutoModelForCausalLM.from_pretrained(ckpt, dtype = torch.float16).state_dict()
    get = lambda name: sd[name].float().numpy()
    D, KV = c.hidden_size // c.num_attention_heads, c.num_key_value_heads
    g = Graph()
    theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
    ang = np.outer(np.arange(MAXLEN), 1.0 / theta ** (np.arange(0, D, 2) / D))
    cos, sin = g.const("cos", np.cos(ang).astype(np.float32)), g.const("sin", np.sin(ang).astype(np.float32))
    seq = g.op("Reshape", [g.op("Sub", ["total", g.const("one", np.array(1, np.int32))]), g.const("shape1", np.array([1]))])
    norm = lambda x, name: g.op("SimplifiedLayerNormalization", [x, g.const(name, get(name))], axis = -1, epsilon = c.rms_norm_eps)

    def lin(x, name):
        return g.linear(x, g.weight(name, get(name)))

    table = g.weight("embed", get("model.embed_tokens.weight"))
    x = g.embed("input_ids", table)
    for i in range(c.num_hidden_layers):
        p = f"model.layers.{i}."
        n = norm(x, p + "input_layernorm.weight")
        q, k, v = (lin(n, p + f"self_attn.{a}_proj.weight") for a in "qkv")
        a, _, _ = g.op("GroupQueryAttention", [q, k, v, f"past_key_{i}", f"past_value_{i}", seq, "total", cos, sin],
                       [f"attn_{i}", f"present_key_{i}", f"present_value_{i}"], MS, num_heads = c.num_attention_heads,
                       kv_num_heads = KV, do_rotary = 1)
        x = g.op("Add", [x, lin(a, p + "self_attn.o_proj.weight")])
        n = norm(x, p + "post_attention_layernorm.weight")
        gate = lin(n, p + "mlp.gate_proj.weight")
        gate = g.op("Mul", [gate, g.op("Sigmoid", [gate])])                     # SiLU
        x = g.op("Add", [x, lin(g.op("Mul", [gate, lin(n, p + "mlp.up_proj.weight")]), p + "mlp.down_proj.weight")])
    last = g.op("Gather", [x, g.const("minus1", np.array([-1]))], axis = 1)
    logits = g.linear(norm(last, "model.norm.weight"), table)
    g.op("ArgMax", [g.op("Reshape", [logits, g.const("row", np.array([1, -1]))])], ["next"], axis = 1, keepdims = 0)

    info = h.make_tensor_value_info
    kv = lambda kind, length: [info(f"{kind}_{a}_{i}", T.FLOAT, [1, KV, length, D]) for i in range(c.num_hidden_layers) for a in ("key", "value")]
    graph = h.make_graph(g.nodes, "math-lm", [info("input_ids", T.INT64, [1, "q"]), info("total", T.INT32, [])] + kv("past", "past"),
                         [info("next", T.INT64, [1])] + kv("present", "total_len"), g.inits)
    model = h.make_model(graph, opset_imports = [h.make_opsetid("", 18), h.make_opsetid(MS, 1)], ir_version = 9)
    onnx.save(model, out)
    print(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB, {len(g.nodes)} nodes")


def checkpoint(entry, repo):
    """Local folder with the entry's model and tokenizer."""
    name, sub = entry.pop("model", None), entry.pop("run", None)
    if name is None and os.path.isdir(repo):
        return os.path.normpath(os.path.join(repo, sub))
    from huggingface_hub import snapshot_download
    if name is not None:
        return snapshot_download(name, allow_patterns = ["*.json", "*.safetensors", "*.txt"])
    prefix = "" if sub == "." else sub + "/"
    return os.path.join(snapshot_download(repo, allow_patterns = [prefix + f for f in ("*.json", "*.safetensors", "*.txt")]), prefix)


def upToDate(path, ckpt):
    sources = [os.path.abspath(__file__), f"{ckpt}/model.safetensors"]
    return os.path.exists(path) and all(os.path.getmtime(path) > os.path.getmtime(f) for f in sources if os.path.exists(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("listing", help = "which models to offer, in menu order")
    ap.add_argument("out")
    ap.add_argument("--repo", default = REPO, help = "Hugging Face repository or local folder with the run folders")
    ap.add_argument("--only", nargs = "*", default = [], help = "export just these ids (models.json then lists only them)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok = True)
    spec = json.load(open(a.listing, encoding = "utf-8"))
    if a.only:
        spec["models"] = [m for m in spec["models"] if m["id"] in a.only]
        spec["default"] = spec["default"] if spec["default"] in a.only else spec["models"][-1]["id"]
    assert spec["default"] in [m["id"] for m in spec["models"]]
    for m in spec["models"]:
        ckpt = checkpoint(m, a.repo)
        m["file"] = m["id"] + ".onnx"
        path = f"{a.out}/{m['file']}"
        if not upToDate(path, ckpt):
            export(ckpt, path)
        with open(path, "rb") as fh:
            m["version"] = hashlib.file_digest(fh, "sha256").hexdigest()[:12]
        m["bytes"] = os.path.getsize(path)
        if m["id"] == spec["default"]:                               # all models share the tokenizer
            for f in ("tokenizer.json", "tokenizer_config.json"):
                shutil.copy(f"{ckpt}/{f}", a.out)
    with open(f"{a.out}/models.json", "w", encoding = "utf-8") as fh:
        json.dump(spec, fh, indent = 1)
    print(f"{len(spec['models'])} models, {sum(m['bytes'] for m in spec['models']) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
