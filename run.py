"""neuronx-cc internal error NCC_IBCG901 when compiling a SimCLR-style (NT-Xent) loss.

The loss masks the self-similarity diagonal with a boolean mask built by index assignment
(`mask[idx, idx] = True`). Building the same mask with `torch.eye` compiles.

    python run.py [index_put|eye] [N]
"""
import sys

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

mode = sys.argv[1] if len(sys.argv) > 1 else "index_put"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def nt_xent(z_i, z_j, temperature=0.5):
    z = F.normalize(torch.cat([z_i, z_j]), dim=-1)
    two_n = z.size(0)
    idx = torch.arange(two_n, device=z.device)
    logits = z @ z.T / temperature
    if mode == "index_put":
        mask = torch.zeros(two_n, two_n, dtype=torch.bool, device=z.device)
        mask[idx, idx] = True
    else:
        mask = torch.eye(two_n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(mask, -torch.inf)
    return F.cross_entropy(logits, (idx + two_n // 2) % two_n)


print(versions())
g = torch.Generator().manual_seed(0)
z = [torch.randn(n, 64, generator=g) for _ in range(2)]
ref_in = [t.clone().requires_grad_(True) for t in z]
ref = nt_xent(*ref_in)
ref.backward()

xs = [t.clone().to("neuron").requires_grad_(True) for t in z]
eager = nt_xent(*xs)
print(f"mask={mode} N={n}")
print(f"  cpu loss      {float(ref):.6f}")
print(f"  eager loss    {float(eager.detach().cpu()):.6f}")
xs = [t.clone().to("neuron").requires_grad_(True) for t in z]
try:
    loss = torch.compile(nt_xent, backend="neuron", dynamic=False)(*xs)
    loss.backward()
    print(f"  compiled loss {float(loss.detach().cpu()):.6f}, max grad diff {float((xs[0].grad.cpu() - ref_in[0].grad).abs().max()):.1e}")
    print("RESULT: compiles and matches" if abs(float(loss.detach().cpu()) - float(ref)) < 1e-4 else "RESULT: compiles, WRONG value")
except Exception as e:  # noqa: BLE001
    msg = " ".join(str(e).split())
    i = msg.find("NCC_")
    print("  compiled: " + (msg[i - 1 : i + 170] if i >= 0 else msg[:300]))
    print("RESULT: BUG REPRODUCED (compiler error)")
