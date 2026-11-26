"""Raslila v4: a 3D cortex that thinks in loops (docs/10_Research_and_v4_Design.md).

    tokens -> PRELUDE (unique layers) -> CORTEX (a full-width core of layers,
    looped r times, the input re-injected every loop) -> CODA (unique layers)
    -> next token

Why this shape: v2/v3 cut the width into many isolated narrow blocks and lost
to a same-size transformer by ~0.2 nats. Every looped model that works keeps
ONE full-width state (Huginn, Mixture-of-Recursions, TRM), and at EQUAL
PARAMETERS looped models beat a standard transformer, mostly on reasoning
(Saunshi et al. 2025; Geiping et al. 2025). Prelude/core/coda with unique
first and last layers is the best sharing pattern in both MoR ("Middle-Cycle")
and Saunshi ("middle looping").

The 3D cube: the core's d_model neurons are laid out as a cube
`cube_shape` (512 = 8x8x8, 1024 = 8x8x16). Every loop still mixes the whole
width (attention + MLP), so nothing is cut off. The layout is used to MEASURE
brain-likeness (scripts/brain_metrics.py) and, optionally, by a spatial
smoothness loss (`topo_weight`, TopoLM). TopoLM's loss cost +0.11 val loss at
its tuned weight, so it is off by default and is its own experiment.

Training recipe (Huginn, arXiv 2502.05171):
  * a random number of loops per step from a log-normal Poisson
    distribution (mean `mean_loops`, heavy tail up to `max_train_loops`),
    the same for all GPUs in a step (seeded by the step)
  * the state starts as random noise; the prelude output e is re-injected in
    every loop by concatenation + a learned adapter: s = core(A([s; e]))
  * only the FINAL output gets the loss; gradients flow through the last
    `backprop_loops` loops only, so memory does not grow with thinking time
  * "sandwich" norms (normalise before and after each sublayer): the norm
    setup that made Huginn's recurrence trainable at scale.
At evaluation the model is read out after several loop counts (`exit_at`),
which is how the accuracy-vs-thinking-time curve is measured.
"""
import math
import random
from dataclasses import dataclass, asdict, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .nn_common import RMSNorm, swiglu_hidden, rope_tables, apply_rope, init_linear_


@dataclass
class CortexConfig:
    vocab_size: int = 32768
    d_model: int = 1024
    n_heads: int = 16
    n_prelude: int = 2
    n_core: int = 6
    n_coda: int = 2
    cube_shape: Optional[List[int]] = None        # e.g. [8, 8, 16]; product must be d_model
    mean_loops: float = 4.0                       # mean loops per training step
    max_train_loops: int = 16                     # cap of the heavy tail during training
    backprop_loops: int = 4                       # gradients through the last k loops only
    test_loops: int = 8                           # default loops at evaluation / generation
    eval_loops: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    init_state_std: float = 1.0
    halt_kl: float = 5e-4                         # "am I done?": stop when the answer stops changing
    halt_min_loops: int = 2
    topo_weight: float = 0.0                      # TopoLM-style 3D smoothness loss (0 = off)
    topo_neighbourhoods: int = 4
    topo_radius: int = 2
    rope_theta: float = 10000.0
    activation_checkpoint: bool = False
    arch: str = 'cortex'
    # ---- v5: learned per-token depth (Mixture-of-Recursions, expert choice) ----
    # capacities[r] = fraction of tokens that run loop r+1, e.g. [1, 1, .5, .25]:
    # every token runs 2 loops, the router picks the half that most needs a 3rd,
    # a quarter of all tokens get a 4th. None = v4 (random loop count, all tokens).
    capacities: Optional[List[float]] = None
    router_aux_weight: float = 0.01               # BCE: router score > 0.5 <=> selected (causal inference)
    router_threshold: float = 0.5                 # inference: continue while sigmoid(score) > this
    routed_free_loops: int = 1                    # leading loops run without gradients

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        if self.cube_shape is not None and math.prod(self.cube_shape) != self.d_model:
            raise ValueError('cube_shape {} does not multiply to d_model {}'.format(self.cube_shape, self.d_model))
        if min(self.n_core, self.backprop_loops, self.test_loops) < 1:
            raise ValueError('n_core, backprop_loops and test_loops must be >= 1')
        if self.capacities is not None:
            c = [float(x) for x in self.capacities]
            if not c or c[0] != 1.0 or any(not 0 < x <= 1 for x in c) or any(b > a for a, b in zip(c, c[1:])):
                raise ValueError('capacities must start at 1.0, lie in (0, 1] and never increase: {}'.format(c))
            n_dense = sum(1 for x in c if x == 1.0)
            if not 0 <= self.routed_free_loops < len(c) or self.routed_free_loops >= n_dense + 1:
                raise ValueError('routed_free_loops must be < the number of dense (capacity 1) loops + 1')
            self.capacities = c

    def to_dict(self):
        return asdict(self)


class SandwichBlock(nn.Module):
    """Transformer layer with norms before AND after each sublayer (Huginn).

    x^ = n2(x + Attn(n1(x)));  x = n4(x^ + MLP(n3(x^)))
    The trailing norms keep the state's scale fixed however many times the
    block is applied, which a plain pre-norm residual stream does not.
    """

    def __init__(self, d, heads, out_scale):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n1, self.n2, self.n3, self.n4 = RMSNorm(d), RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        f = swiglu_hidden(d)
        self.w12 = nn.Linear(d, 2 * f, bias=False)
        self.w3 = nn.Linear(f, d, bias=False)
        init_linear_(self.qkv.weight, d)
        init_linear_(self.o.weight, d, out_scale)
        init_linear_(self.w12.weight, d)
        init_linear_(self.w3.weight, f, out_scale)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).unbind(2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=True)
        x = self.n2(x + self.o(y.transpose(1, 2).reshape(B, T, D)))
        a, b = self.w12(self.n3(x)).chunk(2, dim=-1)
        return self.n4(x + self.w3(F.silu(a) * b))

    # ---- v5 routed paths: tokens that stopped keep their LAST keys/values ----------
    def _qkv(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).unbind(2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        return q, k, v.transpose(1, 2)

    def _finish(self, x, y):
        B, T, D = x.shape
        x = self.n2(x + self.o(y.transpose(1, 2).reshape(B, T, D)))
        a, b = self.w12(self.n3(x)).chunk(2, dim=-1)
        return self.n4(x + self.w3(F.silu(a) * b))

    def forward_masked(self, x, cos, sin, kc, vc, active):
        """All tokens computed; tokens with active=False use cached keys/values
        (kc/vc None = every token active). Returns output and this layer's keys/values."""
        q, k, v = self._qkv(x, cos, sin)
        if kc is not None:
            m = active[:, None, :, None]
            k = torch.where(m, k, kc.to(k.dtype))
            v = torch.where(m, v, vc.to(v.dtype))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._finish(x, y), k, v

    def forward_subset(self, x, cos, sin, kc, vc, idx, mask):
        """Only the selected tokens x [B, k, D] (positions idx [B, k], ascending) are
        computed. They attend to every earlier position: fresh keys/values for selected
        tokens, cached ones for tokens that stopped. Returns output and updated caches."""
        q, k, v = self._qkv(x, cos, sin)
        ix = idx[:, None, :, None].expand(-1, self.h, -1, self.hd)
        kc = kc.to(k.dtype).scatter(2, ix, k)
        vc = vc.to(v.dtype).scatter(2, ix, v)
        y = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask)
        return self._finish(x, y), kc, vc


def sample_loops(rng, mean, cap):
    """Log-normal Poisson (Huginn eq. 1-2): mostly near the mean, heavy tail."""
    rbar = max(1e-3, mean - 1.0)
    sigma = 0.5
    tau = rng.gauss(math.log(rbar) - sigma ** 2 / 2, sigma)
    lam = math.exp(tau)
    # Poisson by inversion (Python's random has no Poisson sampler)
    k, p, u = 0, math.exp(-lam), rng.random()
    c = p
    while u > c and k < 10 * cap:
        k += 1
        p *= lam / k
        c += p
    return int(min(cap, k + 1))


class RaslilaCortex(nn.Module):
    family = 'raslila'
    looped = True

    def __init__(self, cfg: CortexConfig):
        super().__init__()
        self.config = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        eff = cfg.n_prelude + cfg.mean_loops * cfg.n_core + cfg.n_coda
        out_scale = 1.0 / (2 * eff) ** 0.5
        mk = lambda n: nn.ModuleList([SandwichBlock(d, cfg.n_heads, out_scale) for _ in range(n)])
        self.prelude, self.core, self.coda = mk(cfg.n_prelude), mk(cfg.n_core), mk(cfg.n_coda)
        self.adapter = nn.Linear(2 * d, d, bias=False)
        init_linear_(self.adapter.weight, 2 * d)
        self.norm = RMSNorm(d)
        self.router = None
        if cfg.capacities is not None:
            # v5: one score per token per loop: "does this token need another loop?"
            self.router = nn.Linear(d, 1, bias=True)
            nn.init.normal_(self.router.weight, std=0.02 / math.sqrt(d))
            nn.init.constant_(self.router.bias, 1.0)          # start: lean towards continuing
        self._train_loop_rng = random.Random(0)
        self._compiled = False

    # ---- pieces ------------------------------------------------------------------
    def _run(self, blocks, x, cos, sin):
        for blk in blocks:
            if self.config.activation_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        return x

    def _loop(self, s, e, cos, sin):
        return self._run(self.core, self.adapter(torch.cat([s, e], dim=-1)), cos, sin)

    def _readout(self, s, cos, sin):
        return F.linear(self.norm(self._run(self.coda, s, cos, sin)), self.tok_emb.weight)

    def compile_blocks(self):
        """torch.compile each layer, not the whole model: the loop count changes
        every step and would otherwise force a recompile per value."""
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        for blk in list(self.prelude) + list(self.core) + list(self.coda):
            blk.forward = torch.compile(blk.forward)
        if self.router is not None:
            for blk in self.core:
                blk.forward_masked = torch.compile(blk.forward_masked)
                blk.forward_subset = torch.compile(blk.forward_subset)
        self._compiled = True

    def sample_train_loops(self, rng):
        if self.config.capacities is not None:
            return len(self.config.capacities)
        return sample_loops(rng, self.config.mean_loops, self.config.max_train_loops)

    # ---- v5 routed thinking -------------------------------------------------------
    def _router_logit(self, s):
        return self.router(s).squeeze(-1).float()

    def _routed_train(self, e, cos, sin):
        """Training: expert-choice top-k per sequence (static shapes, exact compute).
        Loop r runs only the capacities[r] fraction of tokens the router ranks highest
        among those still thinking; the rest keep their state and their keys/values."""
        cfg = self.config
        B, T, D = e.shape
        s = torch.randn(e.shape, device=e.device).to(e.dtype) * cfg.init_state_std
        kcs = vcs = None
        active = torch.ones(B, T, dtype=torch.bool, device=e.device)
        aux, n_aux = e.new_zeros((), dtype=torch.float32), 0
        pos = torch.arange(T, device=e.device)
        for r, c in enumerate(cfg.capacities):
            free = r < cfg.routed_free_loops
            if r == cfg.routed_free_loops and r > 0:
                s = s.detach()
                kcs = [k.detach() for k in kcs]
                vcs = [v.detach() for v in vcs]
                torch.clear_autocast_cache()       # see the v4 path: no-grad weight casts
            with torch.no_grad() if free else torch.enable_grad():
                if c >= 1.0:
                    x = self.adapter(torch.cat([s, e], dim=-1))
                    nk, nv = [], []
                    for blk in self.core:
                        x, k, v = blk.forward_masked(x, cos, sin, None, None, None)
                        nk.append(k)
                        nv.append(v)
                    s, kcs, vcs = x, nk, nv
                    continue
                logit = self._router_logit(s)
                k = max(1, int(round(c * T)))
                score = logit.masked_fill(~active, float('-inf'))
                idx = score.topk(k, dim=-1).indices.sort(dim=-1).values          # [B, k] positions
                sel = torch.zeros_like(active).scatter(1, idx, True)
                if active.any():
                    aux = aux + F.binary_cross_entropy_with_logits(logit[active], sel[active].float())
                    n_aux += 1
                active = sel
                g = torch.sigmoid(logit.gather(1, idx)).unsqueeze(-1)           # [B, k, 1]
                gi = idx.unsqueeze(-1).expand(-1, -1, D)
                s_a, e_a = s.gather(1, gi), e.gather(1, gi)
                x = self.adapter(torch.cat([s_a, e_a], dim=-1))
                cg, sg = cos[idx].unsqueeze(1), sin[idx].unsqueeze(1)             # [B, 1, k, hd]
                mask = (pos[None, None, None, :] <= idx[:, None, :, None])          # [B, 1, k, T]
                for li, blk in enumerate(self.core):
                    x, kcs[li], vcs[li] = blk.forward_subset(x, cg, sg, kcs[li], vcs[li], idx, mask)
                # forward value = the loop output; the router gets the gradient of
                # "how much did this update help" (straight-through gate, MoR-style)
                upd = s_a + (x - s_a) * (g / g.detach()).to(x.dtype)
                s = s.scatter(1, gi, upd.to(s.dtype))
        return s, (aux / max(1, n_aux))

    @torch.no_grad()
    def _routed_eval(self, e, cos, sin, loops, exits_set):
        """Inference: causal. A token keeps thinking while its router score is above
        the threshold (its own state only: no peeking at later tokens), up to `loops`."""
        cfg = self.config
        B, T, D = e.shape
        gen = torch.Generator(device='cpu').manual_seed(1234)
        s = torch.randn(e.shape, generator=gen).to(e.device, e.dtype) * cfg.init_state_std
        n_dense = sum(1 for c in cfg.capacities if c >= 1.0)
        kcs = vcs = None
        active = torch.ones(B, T, dtype=torch.bool, device=e.device)
        used = torch.zeros(B, T, dtype=torch.float32, device=e.device)
        exits, labels, mean_used = [], [], []
        for r in range(1, loops + 1):
            if r > n_dense:
                active = active & (torch.sigmoid(self._router_logit(s)) > cfg.router_threshold)
            x = self.adapter(torch.cat([s, e], dim=-1))
            nk, nv = [], []
            for li, blk in enumerate(self.core):
                x, k, v = blk.forward_masked(x, cos, sin, None if kcs is None else kcs[li],
                                             None if vcs is None else vcs[li], active)
                nk.append(k)
                nv.append(v)
            kcs, vcs = nk, nv
            s = torch.where(active.unsqueeze(-1), x, s)
            used += active.float()
            if r in exits_set:
                exits.append(self._readout(s, cos, sin))
                labels.append(r)
                mean_used.append(float(used.mean()))
        return s, exits, labels, mean_used, used

    # ---- forward -------------------------------------------------------------------
    def forward(self, idx, loops=None, exit_at=None, think_cycles=None, halt=None, return_state=False):
        """loops: loop count (training: sampled by the caller; default test_loops
        at eval, mean_loops in training). exit_at: list of loop counts to read
        out (evaluation only). think_cycles is accepted as an alias of loops."""
        cfg = self.config
        B, T = idx.shape
        cos, sin = rope_tables(T, cfg.d_model // cfg.n_heads, cfg.rope_theta, idx.device)
        if loops is None:
            loops = think_cycles
        if exit_at:
            exits_set = sorted(set(int(x) for x in exit_at))
            loops = exits_set[-1]
        elif loops is None:
            loops = int(round(cfg.mean_loops)) if self.training else cfg.test_loops
        loops = int(loops)

        e = self._run(self.prelude, self.tok_emb(idx), cos, sin)
        if self.router is not None:
            return self._routed_forward(e, cos, sin, loops, exit_at, return_state)
        gen = torch.Generator(device='cpu').manual_seed(1234) if not self.training else None
        s = (torch.randn(e.shape, generator=gen) if gen is not None
             else torch.randn(e.shape, device=e.device)).to(e.device, e.dtype) * cfg.init_state_std

        exits, labels = [], []
        if halt and not self.training and not exit_at:
            # Adaptive thinking (Huginn sec. 6.1; the "am I done?" step HRM's
            # analysis found mattered): read out after every loop and stop as
            # soon as the next-token distribution at the last position stops
            # changing (KL below halt_kl). `loops` is then the cap.
            prev = None
            used = loops
            for r in range(1, loops + 1):
                s = self._loop(s, e, cos, sin)
                lg = self._readout(s, cos, sin)
                lp = lg[:, -1].float().log_softmax(-1)
                if prev is not None and r >= cfg.halt_min_loops:
                    kl = (prev.exp() * (prev - lp)).sum(-1).max()
                    if float(kl) < cfg.halt_kl:
                        used = r
                        break
                prev = lp
            return {'logits': lg, 'exit_logits': [lg], 'exit_loops': [used],
                    'sweeps': used, 'cycles_used': used}
        if exit_at:
            for r in range(1, loops + 1):
                s = self._loop(s, e, cos, sin)
                if r in exits_set:
                    exits.append(self._readout(s, cos, sin))
                    labels.append(r)
        else:
            k = cfg.backprop_loops if (self.training and torch.is_grad_enabled()) else loops
            n_free = max(0, loops - k)
            if n_free:
                with torch.no_grad():
                    for _ in range(n_free):
                        s = self._loop(s, e.detach(), cos, sin)
                s = s.detach()
                # Autocast caches the bf16 copy of each weight on first use and
                # reuses it for the rest of the region. A copy made under no_grad
                # has no autograd link, so the loops below would give the core and
                # adapter NO gradient (DDP then fails with "did not receive grad").
                torch.clear_autocast_cache()
            for _ in range(loops - n_free):
                s = self._loop(s, e, cos, sin)
            exits.append(self._readout(s, cos, sin))
            labels.append(loops)

        out = {'logits': exits[-1], 'exit_logits': exits, 'exit_loops': labels,
               'sweeps': loops, 'cycles_used': loops}
        if self.training and cfg.topo_weight > 0 and cfg.cube_shape:
            out['aux_loss'] = cfg.topo_weight * self.topo_loss(s)
        if return_state:
            out['state'] = s
        return out

    def _routed_forward(self, e, cos, sin, loops, exit_at, return_state):
        cfg = self.config
        if self.training and torch.is_grad_enabled() and not exit_at:
            s, aux = self._routed_train(e, cos, sin)
            n = len(cfg.capacities)
            out = {'logits': self._readout(s, cos, sin), 'sweeps': n, 'cycles_used': n,
                   'aux_loss': cfg.router_aux_weight * aux, 'mean_loops': float(sum(cfg.capacities))}
            out['exit_logits'], out['exit_loops'] = [out['logits']], [n]
            if cfg.topo_weight > 0 and cfg.cube_shape:
                out['aux_loss'] = out['aux_loss'] + cfg.topo_weight * self.topo_loss(s)
        else:
            exits_set = sorted(set(int(x) for x in exit_at)) if exit_at else [int(loops)]
            s, exits, labels, mean_used, used = self._routed_eval(e, cos, sin, exits_set[-1], set(exits_set))
            out = {'logits': exits[-1], 'exit_logits': exits, 'exit_loops': labels,
                   'sweeps': exits_set[-1], 'cycles_used': exits_set[-1],
                   'mean_loops': mean_used[-1], 'mean_loops_by_exit': mean_used, 'loops_used': used}
        if return_state:
            out['state'] = s
        return out

    # ---- per-token adaptive thinking ------------------------------------------------
    @torch.no_grad()
    def adaptive_forward(self, idx, threshold, cap=None, min_loops=1):
        """Each token decides for itself how many loops it needs.

        After every loop, a token whose state moved less than `threshold`
        (relative change ||s_r - s_{r-1}|| / ||s_{r-1}||) is DONE: its state is
        frozen from then on, so later tokens still attend to it, but it is not
        updated again. A token that is still changing keeps looping, up to `cap`.
        The check costs nothing extra (no readout per loop). Stops early once
        every token is done.

        Returns logits and `loops_used` [B, T]. Compute is reported as loops
        actually used per token; this dense implementation still runs the core on
        frozen tokens, so the wall-clock saving needs gather-based execution (or
        token-by-token generation, where it is natural)."""
        cfg = self.config
        cap = int(cap or cfg.max_train_loops)
        B, T = idx.shape
        cos, sin = rope_tables(T, cfg.d_model // cfg.n_heads, cfg.rope_theta, idx.device)
        e = self._run(self.prelude, self.tok_emb(idx), cos, sin)
        gen = torch.Generator(device='cpu').manual_seed(1234)
        s = torch.randn(e.shape, generator=gen).to(e.device, e.dtype) * cfg.init_state_std
        done = torch.zeros(B, T, dtype=torch.bool, device=idx.device)
        used = torch.zeros(B, T, dtype=torch.long, device=idx.device)
        for r in range(1, cap + 1):
            new = self._loop(s, e, cos, sin)
            used += (~done).long()
            if r > 1:
                delta = (new.float() - s.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)
                s = torch.where(done.unsqueeze(-1), s, new)
                if r >= min_loops:
                    done |= delta < threshold
            else:
                s = new
            if bool(done.all()):
                break
        return {'logits': self._readout(s, cos, sin), 'loops_used': used}

    # ---- 3D spatial smoothness (TopoLM, arXiv 2410.11516, eq. 1) -------------------
    def unit_coords(self):
        sh = self.config.cube_shape
        g = torch.stack(torch.meshgrid(*[torch.arange(n) for n in sh], indexing='ij'), -1)
        return g.reshape(-1, 3).float()

    def topo_loss(self, s, max_tokens=1024):
        """Neighbouring cube neurons should respond alike: 0.5 * (1 - corr(r, 1/(d+1)))
        over random neighbourhoods, r = pairwise activation correlation."""
        cfg = self.config
        coords = self.unit_coords().to(s.device)
        x = s.reshape(-1, s.size(-1)).float()
        if x.size(0) > max_tokens:
            x = x[torch.randperm(x.size(0), device=x.device)[:max_tokens]]
        losses = []
        for _ in range(cfg.topo_neighbourhoods):
            c = coords[torch.randint(0, coords.size(0), (1,)).item()]
            idx = ((coords - c).abs().amax(-1) <= cfg.topo_radius).nonzero().squeeze(-1)
            if idx.numel() < 3:
                continue
            a = x[:, idx]
            a = (a - a.mean(0)) / (a.std(0) + 1e-5)
            corr = (a.t() @ a) / a.size(0)
            cc = coords[idx]
            inv = 1.0 / (torch.cdist(cc, cc, p=float('inf')) + 1.0)
            iu = torch.triu_indices(idx.numel(), idx.numel(), 1, device=s.device)
            r, dv = corr[iu[0], iu[1]], inv[iu[0], iu[1]]
            r, dv = r - r.mean(), dv - dv.mean()
            pear = (r * dv).sum() / (r.norm() * dv.norm() + 1e-8)
            losses.append(0.5 * (1 - pear))
        return torch.stack(losses).mean() if losses else s.new_zeros(())

    # ---- accounting -----------------------------------------------------------------
    def _layer_flops(self, seq_len):
        d = self.config.d_model
        f = swiglu_hidden(d)
        return 2 * (4 * d * d + 3 * d * f) + 4 * seq_len * d

    def flops_per_token(self, seq_len, sweeps=None, exits=1):
        """Training FLOPs per token for one step that ran `sweeps` loops: forward
        through every loop, backward (2x forward) only through the last
        backprop_loops loops plus prelude/coda. Chinchilla-style accounting."""
        c = self.config
        L = self._layer_flops(seq_len)
        adapter = 2 * 2 * c.d_model * c.d_model
        loop_f = c.n_core * L + adapter
        head = 2 * c.d_model * c.vocab_size
        ends = (c.n_prelude + c.n_coda) * L + head
        if c.capacities is not None:
            # v5: loop r costs capacities[r] of a full loop (only selected tokens run);
            # gradients through every loop after routed_free_loops
            fwd = ends + sum(c.capacities) * (loop_f + 2 * c.d_model)
            bwd = 2 * (ends + sum(c.capacities[c.routed_free_loops:]) * (loop_f + 2 * c.d_model))
            return fwd + bwd
        loops = int(sweeps if sweeps is not None else c.test_loops)
        fwd = ends + loops * loop_f
        bwd = 2 * (ends + min(loops, c.backprop_loops) * loop_f)
        return fwd + bwd

    def expected_flops_per_token(self, seq_len, n=4000):
        if self.config.capacities is not None:
            return self.flops_per_token(seq_len)
        rng = random.Random(7)
        return sum(self.flops_per_token(seq_len, self.sample_train_loops(rng)) for _ in range(n)) / n

    def inference_flops_per_token(self, seq_len, loops=None):
        c = self.config
        loops = loops or c.test_loops
        L = self._layer_flops(seq_len)
        return (c.n_prelude + c.n_coda) * L + loops * (c.n_core * L + 4 * c.d_model ** 2) + 2 * c.d_model * c.vocab_size
