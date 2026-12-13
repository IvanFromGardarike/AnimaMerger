"""CPU merge math. No file I/O, command parsing, user interface or process exits."""
from collections import defaultdict
import math

import torch

from auto_math import scale_auto_m


MODES = ["add", "ties", "dare_ties", "svd_delta", "topk", "dare", "ortho", "ortho_delta", "normdir"]


CONSENSUS = ("ties", "dare_ties")


def consensus_delta(left, right, mode, density, gen):
    """Prune each task vector independently, elect by signed sum, average agreeing votes."""
    def prune(x):
        if density == 1:
            return x
        if mode == "dare_ties":
            return x * (torch.rand(x.shape, generator=gen) < density) / density
        k = max(1, int(x.numel() * density))
        flat = x.flatten()
        idx = flat.abs().topk(k, sorted=False).indices
        return torch.zeros_like(flat).scatter_(0, idx, flat[idx]).view_as(x)

    x, y = prune(left), prune(right)
    vote = (x + y).sign()
    agree_x, agree_y = x.sign() == vote, y.sign() == vote
    return (x * agree_x + y * agree_y) / (1 + (agree_x & agree_y).float())


def svd_delta(d, rank, seed):
    matrix = d.reshape(d.shape[0], -1)
    limit = min(matrix.shape)
    if rank >= limit:
        return d
    if limit <= rank + 8:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            u, s, v = torch.svd_lowrank(matrix, q=rank + 8, niter=4)
        vh = v.T
    return ((u[:, :rank] * s[:rank]) @ vh[:rank]).reshape_as(d)


def apply_mode(a, d, m, mode, density=0.2, gen=None, c=None, proj=1.0, svd_rank=64):
    """a — weights of A (float), d — delta B-C (float), m — multiplier. Returns new weights.
    c — weights of C (float), needed for ortho_delta and consensus modes; proj — share of the parallel part to remove."""
    if mode == "svd_delta":
        if d.dim() < 2 or not d.numel():
            return a + m * d
        return a + m * svd_delta(d, svd_rank, gen.initial_seed() if gen is not None else 0)
    if mode in CONSENSUS:
        return torch.lerp(a, c + consensus_delta(a - c, d, mode, density, gen), m)
    if mode == "add" or d.numel() < 2:
        return (m * d).add_(a)
    if mode == "topk":
        # Only the strongest changes: the `density` share of elements with the largest |d|.
        k = max(1, int(d.numel() * density))
        if k >= d.numel():
            return a + m * d
        flat = d.abs().flatten()
        indices = torch.topk(flat, k, sorted=False).indices
        keep = torch.zeros_like(flat, dtype=torch.bool)
        keep[indices] = True
        return a + m * d * keep.reshape(d.shape)
    if mode == "dare":
        # Randomly keep a `density` share of the delta and rescale by 1/density.
        keep = torch.rand(d.shape, generator=gen) < density
        return a + m * d * keep / max(density, 1e-6)
    if mode == "ortho":
        # Remove the part of the delta parallel to A: add only what's "new".
        if a.dim() >= 2:
            a2, d2 = a.reshape(a.shape[0], -1), d.reshape(d.shape[0], -1)
            proj = (d2 * a2).sum(1, keepdim=True) / (a2.pow(2).sum(1, keepdim=True) + 1e-12)
            return a + m * (d2 - proj * a2).reshape(a.shape)
        proj = (d * a).sum() / (a.pow(2).sum() + 1e-12)
        return a + m * (d - proj * a)
    if mode == "ortho_delta":
        # Remove the part of the delta parallel to A's own change (A - C), row by row:
        # whatever B pushes in the same (or opposite) direction as A already went is dropped,
        # only the genuinely new part is added. Where A == C (e.g. untouched blocks) nothing is removed.
        r = a - c
        if a.dim() >= 2:
            r2, d2 = r.reshape(r.shape[0], -1), d.reshape(d.shape[0], -1)
            coef = (d2 * r2).sum(1, keepdim=True) / (r2.pow(2).sum(1, keepdim=True) + 1e-12)
            return a + m * (d2 - proj * coef * r2).reshape(a.shape)
        coef = (d * r).sum() / (r.pow(2).sum() + 1e-12)
        return a + m * (d - proj * coef * r)
    if mode == "normdir":
        # Direction as in a plain merge, row length = blend of the lengths of A and A+d.
        w = a + m * d
        if a.dim() < 2:
            return w
        a2, w2, f2 = a.reshape(a.shape[0], -1), w.reshape(w.shape[0], -1), (a + d).reshape(a.shape[0], -1)
        mag = (1 - m) * a2.norm(dim=1, keepdim=True) + m * f2.norm(dim=1, keepdim=True)
        return (w2 / (w2.norm(dim=1, keepdim=True) + 1e-12) * mag).reshape(a.shape)
    raise ValueError(f"Unknown mode {mode}")


class MergeEngine:
    """One instance per ordered tensor stream. Consume each grid before advancing."""

    def __init__(self, mode="add", *, density=.2, seed=0, proj=1., svd_rank=64):
        if mode not in MODES or not 0 < density <= 1 or svd_rank < 1 or not math.isfinite(proj):
            raise ValueError("Invalid merge settings")
        self.mode, self.density, self.seed = mode, density, seed
        self.proj, self.svd_rank = proj, svd_rank
        self.shared = torch.Generator().manual_seed(seed)
        self.generators = None

    def merge(self, a, b, c, factors, *, inspect=None):
        """Yield one CPU tensor per factor. Zero factors reuse A. Treat all outputs as read-only."""
        factors = tuple(factors)
        if not factors or not all(math.isfinite(f) for f in factors):
            raise ValueError("Expected finite multipliers")
        if not (a.shape == b.shape == c.shape) or any(x.device.type != "cpu" for x in (a, b, c)):
            raise ValueError("Expected matching CPU tensors")
        if self.mode == "dare":
            if self.generators is None:
                self.generators = [torch.Generator().manual_seed(self.seed) for _ in factors]
            if len(self.generators) != len(factors):
                raise ValueError("DARE grid width changed within one stream")
        af, bf, cf = a.float(), b.float(), c.float()
        del b, c
        delta = bf - cf
        if inspect is not None:
            inspect(af, bf, cf, delta)
        del bf
        if self.mode not in (*CONSENSUS, "ortho_delta"):
            cf = None
        target = None
        if a.dim() >= 2 and delta.numel():
            if self.mode in CONSENSUS:
                target = cf + consensus_delta(af - cf, delta, self.mode, self.density, self.shared)
            elif self.mode == "svd_delta":
                delta = svd_delta(delta, self.svd_rank, self.seed)
        if target is not None:
            del delta, cf
        for i, factor in enumerate(factors):
            gen = self.generators[i] if self.generators else self.shared
            if factor == 0:
                if self.mode == "dare" and a.dim() >= 2 and a.numel() >= 2:
                    torch.rand(a.shape, generator=gen)
                yield a
            elif target is not None:
                yield torch.lerp(af, target, factor)
            elif a.dim() < 2 or self.mode == "svd_delta" or not delta.numel():
                yield (factor * delta).add_(af)
            else:
                yield apply_mode(af, delta, factor, self.mode, self.density, gen, c=cf, proj=self.proj)


class NoMatchingBlocks(ValueError):
    """No usable nonzero block measurements."""


def tune_parameters(models, indexes, mode, rank_cap, seed):
    """Estimate one global setting on up to twelve evenly spaced matched matrices."""
    from statistics import median_high
    if mode not in ("topk", "dare", *CONSENSUS, "svd_delta"):
        return {}
    a, b, c = models
    ia, ib, ic = indexes
    keys = [k for k in ia if k[0] == "b" and k in ib and k in ic
            and len(a.shape(ia[k])) >= 2 and math.prod(a.shape(ia[k])) > 1
            and a.shape(ia[k]) == b.shape(ib[k]) == c.shape(ic[k])]
    if len(keys) > 12:
        keys = [keys[round(i * (len(keys) - 1) / 11)] for i in range(12)]
    estimates = []
    for k in keys:
        base = c.get(ic[k]).float()
        vectors = [b.get(ib[k]).float() - base]
        if mode in CONSENSUS:
            vectors.append(a.get(ia[k]).float() - base)
        for x in vectors:
            scale = x.abs().max()
            if not torch.isfinite(scale):
                raise ValueError(f"NaN/Inf: {ia[k]}")
            if not scale:
                continue
            x = x / scale
            if mode == "svd_delta":
                mat = x.reshape(x.shape[0], -1)
                q = min(rank_cap + 8, min(mat.shape))
                if q == min(mat.shape):
                    values = torch.linalg.svdvals(mat)
                else:
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed)
                        _, values, _ = torch.svd_lowrank(mat, q=q, niter=4)
                cumulative = values.square().cumsum(0)
                rank = int(torch.searchsorted(cumulative, .9 * x.square().sum())) + 1
                estimates.append(min(rank, rank_cap, q))
            elif mode in ("dare", "dare_ties"):
                # Limit relative stddev of retained energy to 20% on this vector.
                power = x.square()
                concentration = float(power.square().sum()) / float(power.sum()) ** 2
                estimates.append(max(.5, concentration / (concentration + .04)))
            else:
                energy = x.square().flatten().sort(descending=True).values.cumsum_(0)
                keep = int(torch.searchsorted(energy, .9 * energy[-1])) + 1
                estimates.append(keep / x.numel())
    if not estimates:
        return {}
    value = median_high(estimates)
    if mode == "svd_delta":
        return {"svd_rank": value, "samples": len(estimates)}
    return {"density": min(1., max(.02, math.ceil(value * 100) / 100)), "samples": len(estimates)}


def recommend_merge(models, indexes, target_pct, mode="add", seed=0, rank_cap=64, proj=1., *, on_step=None):
    """Measure the unit step of the selected linear merge, excluding non-block tensors."""
    if mode == "normdir":
        raise ValueError("Auto M does not support nonlinear normdir")
    settings = tune_parameters(models, indexes, mode, rank_cap, seed)
    gen = torch.Generator().manual_seed(seed)
    a, b, c = models
    ia, ib, ic = indexes
    sums = defaultdict(lambda: [0., 0.])
    missing = mismatched = matched = 0
    for nk, key in ia.items():
        if on_step is not None:
            on_step()
        if nk not in ib or nk not in ic:
            missing += 1
            continue
        if not (a.shape(key) == b.shape(ib[nk]) == c.shape(ic[nk])):
            mismatched += 1
            continue
        if nk[0] != "b":
            continue
        af = a.get(key).float()
        cf = c.get(ic[nk]).float()
        delta = b.get(ib[nk]).float() - cf
        an = float(af.norm())
        if not torch.isfinite(delta).all() or not math.isfinite(an):
            raise ValueError(f"NaN/Inf: {key}")
        if af.dim() >= 2 and af.numel() and mode != "add":
            delta = apply_mode(af, delta, 1., mode, settings.get("density", 1.), gen,
                               cf, proj, settings.get("svd_rank", rank_cap)) - af
        dn = float(delta.norm())
        if not math.isfinite(an + dn):
            raise ValueError(f"NaN/Inf: {key}")
        sums[nk[1]][0] += an ** 2
        sums[nk[1]][1] += dn ** 2
        matched += 1
    ratios = {i: math.sqrt(d2 / a2) for i, (a2, d2) in sums.items() if a2 > 0 and d2 > 0}
    if not ratios:
        raise NoMatchingBlocks("No matching nonzero blocks")
    measurements = [[i, ratios.get(i, 0.)] for i in sorted(a.blocks)]
    return dict(mode=mode, seed=seed, **settings, **scale_auto_m(measurements, target_pct),
                measurements=measurements, matched=matched, missing=missing, mismatched=mismatched)
