"""NT-Xent (SimCLR) loss under torch.compile(backend="neuron"): which batch sizes and which parts compile.

    python probe.py
"""
import json
import re

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"


def ntxent(z_i, z_j, temperature=0.5, mask_mode="index_put", use_mask=True, loss="cross_entropy"):
    anchors = F.normalize(torch.cat([z_i, z_j], dim=0), dim=-1)
    two_n, n = anchors.size(0), z_i.size(0)
    idx = torch.arange(two_n, device=anchors.device)
    positives = (idx + n) % two_n
    logits = (anchors @ anchors.T) / temperature
    if use_mask:
        if mask_mode == "index_put":
            mask = torch.zeros(two_n, two_n, dtype=torch.bool, device=anchors.device)
            mask[idx, idx] = True
        else:
            mask = torch.eye(two_n, dtype=torch.bool, device=anchors.device)
        logits = logits.masked_fill(mask, -torch.inf)
    if loss == "cross_entropy":
        return F.cross_entropy(logits, positives)
    if loss == "logsumexp":
        return (torch.logsumexp(logits, dim=-1) - logits[idx, positives]).mean()
    return logits.sum()


def short(e):
    msg = " ".join(str(e).split())
    hit = re.search(r"failed to legalize operation '[^']+'|NCC_[A-Z]+\d+[^-]{0,140}|Invalid dtype[^.]{0,60}", msg)
    return f"{type(e).__name__}: {hit.group(0) if hit else msg[:200]}"


def check(n, d=64, **kw):
    g = torch.Generator().manual_seed(n)
    z = [torch.randn(n, d, generator=g) for _ in range(2)]
    ref_in = [t.clone().requires_grad_(True) for t in z]
    ref = ntxent(*ref_in, **kw)
    ref.backward()
    out = {}
    for tag, compiled in (("eager", False), ("compiled", True)):
        xs = [t.clone().to("neuron").requires_grad_(True) for t in z]
        f = torch.compile(lambda a, b: ntxent(a, b, **kw), backend="neuron", dynamic=False) if compiled else (lambda a, b: ntxent(a, b, **kw))
        try:
            l = f(*xs)
            l.backward()
            dl = abs(float(l.detach().cpu()) - float(ref.detach()))
            dg = float((xs[0].grad.cpu() - ref_in[0].grad).abs().max())
            out[tag] = "ok" if dl < 1e-4 and dg < 1e-4 else f"WRONG (loss diff {dl:.1e}, grad diff {dg:.1e})"
        except Exception as e:  # noqa: BLE001
            out[tag] = short(e)
    return out


if __name__ == "__main__":
    # One configuration per process: after a failed compilation the same error can surface again
    # on a later, unrelated call in the same process.
    #   python probe.py N [D] [key=value ...]     e.g.  python probe.py 4 64 use_mask=False
    import sys

    n = int(sys.argv[1])
    d = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 64
    kw = {}
    for a in sys.argv[2:]:
        if "=" in a:
            k, v = a.split("=")
            kw[k] = {"True": True, "False": False}.get(v, v)
    print(versions(), flush=True)
    print("NTXENT", json.dumps({"N": n, "D": d, **kw, **check(n, d=d, **kw)}), flush=True)
