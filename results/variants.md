# NT-Xent loss under torch.compile: which variants compile

`probe.py N [D] [key=value ...]`, one process per row (D=64 unless given).

| N | arguments | compiled |
|---|---|---|
| 4 | D=16 | compiler error `NCC_IBCG901` |
| 2 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 4 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 8 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 16 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 32 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 64 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | compiler error `NCC_IBCG901` |
| 128 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | ok |
| 256 | (default: mask built with `mask[idx, idx] = True`, cross-entropy) | ok |
| 4 | D=256 | compiler error `NCC_IBCG901` |
| 4 | D=1024 | compiler error `NCC_IBCG901` |
| 4 | loss=logsumexp | compiler error `NCC_IBCG901` |
| 32 | loss=logsumexp | compiler error `NCC_IBCG901` |
| 4 | loss=sum use_mask=False | ok |
| 32 | loss=sum use_mask=False | ok |
| 4 | mask_mode=eye | ok |
| 32 | mask_mode=eye | ok |
| 4 | use_mask=False | ok |
| 32 | use_mask=False | ok |
