"""Fast sampling for SmolLM2 (Llama architecture), used for evaluation, voting and RL rollouts.

Why it is faster than `model.generate`:
  * each prompt is run through the model once, and its cache is copied to all n samples;
  * continuous batching: a finished sequence gives its slot to the next one, instead of idling until the batch ends;
  * the GPU is only read back every `syncEvery` tokens, not at every token;
  * each decode step is recorded once as a CUDA graph and replayed: launching its ~1500 small operations from Python takes
    29 ms, whatever the batch size, far longer than the GPU needs to run them;
  * fp16 weights and a preallocated cache (fp32 or bf16 would be slow on a 2080 Ti).
Every slot has its own length, so there is no left padding: slot b writes its next key/value at column pos[b].
"""
import torch
import torch.nn.functional as F


def _rms(x, w, eps):
    f = x.float()                                          # squares overflow fp16
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim = True) + eps)).to(x.dtype) * w


def _rot(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


class Engine:
    NAMES = ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    def __init__(self, model, tokenizer, slots = 256, maxLen = 640, dtype = None, graphs = True):
        c = model.config
        self.model, self.tok = model, tokenizer
        self.dev = next(model.parameters()).device
        self.dtype = dtype or (torch.float16 if self.dev.type == "cuda" else torch.float32)
        self.H, self.KV = c.num_attention_heads, c.num_key_value_heads
        self.D, self.L, self.eps = c.hidden_size // c.num_attention_heads, c.num_hidden_layers, c.rms_norm_eps
        self.slots, self.maxLen, self.eos = slots, maxLen, tokenizer.eos_token_id
        layers = list(model.model.layers)
        self.src = [[layer.get_parameter(n + ".weight") for n in self.NAMES] for layer in layers]
        self.w = [[p.detach().to(self.dtype, copy = True) for p in ps] for ps in self.src]
        self.embSrc, self.normSrc = model.model.embed_tokens.weight, model.model.norm.weight
        self.emb = self.embSrc.detach().to(self.dtype, copy = True)
        self.norm = self.normSrc.detach().to(self.dtype, copy = True)
        theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
        inv = 1.0 / theta ** (torch.arange(0, self.D, 2, device = self.dev).float() / self.D)
        ang = torch.outer(torch.arange(maxLen, device = self.dev).float(), inv)
        ang = torch.cat((ang, ang), -1)
        self.cos, self.sin = ang.cos().to(self.dtype), ang.sin().to(self.dtype)
        self.useGraphs, self.graphs = graphs and self.dev.type == "cuda", {}
        self.cache = None

    @torch.no_grad()
    def sync(self):
        """Copy the current training weights in (call after every optimizer step)."""
        for ws, ps in zip(self.w, self.src):
            torch._foreach_copy_(ws, [p.detach() for p in ps])
        self.emb.copy_(self.embSrc)
        self.norm.copy_(self.normSrc)

    def free(self):
        self.graphs = {}                                   # they point at the cache's memory
        self.cache = None

    def _mlp(self, x, w):
        h = _rms(x, w[5], self.eps)
        return x + F.linear(F.silu(F.linear(h, w[6])) * F.linear(h, w[7]), w[8])

    def _prefill(self, ids, lens):
        """Right-padded prompts [b, P] -> last-token logits, and keys/values [L, 2, b, KV, P, D]."""
        b, P = ids.shape
        x = F.embedding(ids, self.emb)
        cos, sin, kvs, rep = self.cos[:P], self.sin[:P], [], self.H // self.KV
        for w in self.w:
            h = _rms(x, w[0], self.eps)
            q = F.linear(h, w[1]).view(b, P, self.H, self.D).transpose(1, 2)
            k = F.linear(h, w[2]).view(b, P, self.KV, self.D).transpose(1, 2)
            v = F.linear(h, w[3]).view(b, P, self.KV, self.D).transpose(1, 2)
            q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
            kvs.append(torch.stack((k, v)))
            y = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                               is_causal = True)     # padding is on the right: no mask needed
            x = self._mlp(x + F.linear(y.transpose(1, 2).reshape(b, P, -1), w[4]), w)
        last = _rms(x[torch.arange(b, device = self.dev), lens - 1], self.norm, self.eps)
        return F.linear(last, self.emb), torch.stack(kvs)

    def _layer(self, x, w, kv, rows, pos, cos, sin, mask):
        """One decoder layer for one new token per slot; writes its key/value into kv [2, B, KV, T, D] in place."""
        B = x.shape[0]
        h = _rms(x, w[0], self.eps)
        # The H/KV query heads that share a key head are treated as "query positions" of that head: no key copies.
        q = F.linear(h, w[1]).view(B, self.KV, self.H // self.KV, self.D)
        k = F.linear(h, w[2]).view(B, self.KV, 1, self.D)
        v = F.linear(h, w[3]).view(B, self.KV, self.D)
        q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
        kv[0, rows, :, pos] = k[:, :, 0]
        kv[1, rows, :, pos] = v
        y = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask = mask)
        return self._mlp(x + F.linear(y.reshape(B, -1), w[4]), w)

    def decode(self, cache, tok, pos, T):
        """One token for every slot. `cache` [L, 2, B, KV, maxLen, D]; only the first T columns are looked at."""
        rows = torch.arange(tok.shape[0], device = tok.device)
        x = F.embedding(tok, self.emb)
        cos, sin = self.cos[pos][:, None, None], self.sin[pos][:, None, None]
        mask = (torch.arange(T, device = tok.device) <= pos[:, None])[:, None, None]
        for l, w in enumerate(self.w):
            x = self._layer(x, w, cache[l, :, :, :, :T], rows, pos, cos, sin, mask)
        return F.linear(_rms(x, self.norm, self.eps), self.emb)

    def step(self, B, tok, pos, T):
        """decode() on the first B slots, replayed from a recorded graph when on the GPU. The result is overwritten by the
        next step. Weight updates through sync() are in place, so recorded graphs see them."""
        if not self.useGraphs:
            return self.decode(self.cache[:, :, :B], tok, pos, T)
        if (B, T) not in self.graphs:
            t, p = tok.clone(), pos.clone()
            self.decode(self.cache[:, :, :B], t, p, T)     # warm-up; writes the same values the replay will write
            if not self.graphs:
                self.pool, self.stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                g.capture_begin(pool = self.pool)
                out = self.decode(self.cache[:, :, :B], t, p, T)
                g.capture_end()
            torch.cuda.synchronize()
            self.graphs[B, T] = g, t, p, out
        g, t, p, out = self.graphs[B, T]
        t.copy_(tok)
        p.copy_(pos)
        g.replay()
        return out

    @torch.no_grad()
    def generate(self, prompts, n = 1, temperature = 1.0, maxNew = 256, syncEvery = 8, calc = None):
        """temperature 0 = greedy. Returns (promptIds, completions): completions[i][j] is the token list of sample j of
        prompt i, ending with eos if it finished. `calc` (tools.Calculator) may replace sampled tokens by calculator results."""
        dev = self.dev
        pids = self.tok(list(prompts), add_special_tokens = False).input_ids
        assert max(map(len, pids)) + maxNew <= self.maxLen, "prompt too long for maxLen"
        N = len(pids) * n
        order = sorted(range(len(pids)), key = lambda i: -len(pids[i]))      # long first: short ones fill the tail
        queue = [i * n + j for i in order for j in range(n)]
        B = min(self.slots, N)
        if self.cache is None or self.cache.shape[2] < B:
            self.free()
            self.cache = torch.zeros((self.L, 2, B, self.KV, self.maxLen, self.D), dtype = self.dtype, device = dev)
        cache = self.cache[:, :, :B]
        out = torch.full((N + 1, maxNew), -1, dtype = torch.int32, device = dev)     # row N: idle slots write here
        slot = torch.full((B,), N, dtype = torch.long, device = dev)
        cnt, pos, tok = (torch.zeros(B, dtype = torch.long, device = dev) for _ in range(3))
        active = torch.zeros(B, dtype = torch.bool, device = dev)

        def pick(logits):
            if temperature == 0:
                return logits.argmax(-1)
            return torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1)[:, 0]

        syncEvery = 1 if calc else syncEvery                     # it has to see every token
        qPos, free, nBusy, steps = 0, list(range(B)), 0, 0
        while qPos < N or nBusy:
            # refill in groups: a prefill call has a fixed cost, so wait until 1/8 of the slots are free
            if qPos < N and (len(free) >= max(1, B // 8) or not nBusy):
                take = queue[qPos: qPos + len(free)]
                qPos += len(take)
                uniq = list(dict.fromkeys(s // n for s in take))
                for a in range(0, len(uniq), 64):
                    part = uniq[a: a + 64]
                    where = {p: r for r, p in enumerate(part)}
                    mine = [s for s in take if s // n in where]
                    P = max(len(pids[p]) for p in part)
                    ids = torch.tensor([pids[p] + [0] * (P - len(pids[p])) for p in part], device = dev)
                    lens = torch.tensor([len(pids[p]) for p in part], device = dev)
                    logits, kv = self._prefill(ids, lens)
                    src = torch.tensor([where[s // n] for s in mine], device = dev)
                    dst = torch.tensor([free.pop() for _ in mine], device = dev)
                    cache[:, :, dst, :, :P] = kv[:, :, src]
                    first = pick(logits[src])
                    sid = torch.tensor(mine, device = dev)
                    out[sid, 0] = first.int()
                    if calc:
                        calc.start(mine, first.tolist())
                    slot[dst], pos[dst], tok[dst], cnt[dst] = sid, lens[src], first, 1
                    active[dst] = (first != self.eos) & (maxNew > 1)
            T = min(self.maxLen, (int(pos.max()) + syncEvery + 127) // 128 * 128)
            for _ in range(syncEvery):
                nxt = pick(self.step(B, tok, pos, T))
                if calc:
                    nxt = calc.apply(nxt, torch.where(active, slot, -1).tolist())
                target = torch.where(active, slot, N)
                out[target, cnt.clamp(max = maxNew - 1)] = nxt.int()
                step = active.long()
                pos, cnt = pos + step, cnt + step
                tok = torch.where(active, nxt, tok)
                active = active & (nxt != self.eos) & (cnt < maxNew)
                steps += 1
            busy = active.tolist()
            nBusy, free = sum(busy), [b for b, x in enumerate(busy) if not x]
            pos = torch.where(active, pos, torch.zeros_like(pos))            # idle slots must not widen T
            while qPos >= N and B >= 64 and 0 < nBusy <= B // 2:                       # tail: drop the idle slots
                keep = active.nonzero()[:, 0]
                size = B // 2                                                 # halving keeps the number of shapes small
                keep = torch.cat([keep, (~active).nonzero()[: size - nBusy, 0]])
                for l in range(self.L):                                       # layer by layer: little extra memory
                    cache[l, :, :size, :, :T] = cache[l][:, keep, :, :T]
                cache = cache[:, :, :size]
                slot, pos, tok, cnt, active = slot[keep], pos[keep], tok[keep], cnt[keep], active[keep]
                B, free = size, []
        self.lastSteps = steps
        rows = out[:N].cpu().tolist()
        comps = [[t for t in r if t >= 0] for r in rows]
        return pids, [comps[i * n: (i + 1) * n] for i in range(len(pids))]

    def decodeText(self, comp):
        return self.tok.decode(comp, skip_special_tokens = True)
