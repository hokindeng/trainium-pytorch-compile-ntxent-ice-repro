# NCC_IBCG901 (BIRCodeGenLoop assertion) compiling an NT-Xent loss with an index-assigned mask

**Area:** torch.compile · compiler internal error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes

An NT-Xent (SimCLR) loss that masks the diagonal of the similarity matrix with a boolean mask built by index assignment does not compile:

```python
mask = torch.zeros(two_n, two_n, dtype=torch.bool, device=z.device)
mask[idx, idx] = True
logits = logits.masked_fill(mask, -torch.inf)
loss = F.cross_entropy(logits, positives)
```

```
mask=index_put N=8
  cpu loss      2.828416
  eager loss    2.828417
  compiled: [NCC_IBCG901] BIRCodeGenLoop assertion error: neuronxcc/starfish/penguin/targets/codegen/BirCodeGenLoop.py:1138: - Please open a support ticket at …
```

It fails for N = 2, 4, 8, 16, 32, 64 (2N = 4 to 128 rows), for any embedding width, and also when the cross-entropy is written with `logsumexp`. N = 128, 256, 512 compile and match CPU. Building the same mask with `torch.eye(two_n, dtype=torch.bool)` compiles at the sizes tried (N = 4 to 64), as does the loss without the mask ([table](https://github.com/hokindeng/trainium-pytorch-compile-ntxent-ice-repro/blob/main/results/variants.md)). Eager mode is correct.

In the library the same error stops SimCLR, NNCLR, DCL, HCL, RINCE, FlatNCE, ADNCE and BayesNCL from compiling at batch size 4; SimCLR also fails with it at batch 64 and 128, while NNCLR compiles and matches CPU at batch 128. A related assertion from the same pass appeared in one more method (not reduced): `NCC_IBCG901 BIRCodeGenLoop assertion error: Too many strides! {{{{0,+,32}[16],+,4}[8],+,2}[2],+,1}[2]`. [aws-neuron/aws-neuron-sdk#1478](https://github.com/aws-neuron/aws-neuron-sdk/issues/1478) reports NCC_IBCG901 with a different message (tensorcopy partitions).

## Expected

The loss compiles at every batch size, as it does with the `torch.eye` mask.

## Why it matters

NT-Xent is the SimCLR loss and this way of masking the diagonal is common. The failure is an internal assertion that gives no hint about which part of the model caused it, and it depends on the batch size.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py index_put 2
python run.py index_put 8
python run.py index_put 64
python run.py index_put 128
python run.py index_put 512
python run.py eye 8
python run.py eye 64
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the loss with the mask built by index assignment or by `torch.eye`, at a given batch size); `probe.py` (the same loss with one switch per variation; it produced `results/variants.md`); [`results/variants.md`](results/variants.md) (the table referred to above).

## Output on trn2

```
$ python run.py index_put 2
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=index_put N=2
  cpu loss      0.954261
  eager loss    0.954261
  compiled: [NCC_IBCG901] BIRCodeGenLoop assertion error: neuronxcc/starfish/penguin/targets/codegen/BirCodeGenLoop.py:1138: - Please open a support ticket at https://github.com/aws-n
RESULT: BUG REPRODUCED (compiler error)

$ python run.py index_put 8
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=index_put N=8
  cpu loss      2.828416
  eager loss    2.828417
  compiled: [NCC_IBCG901] BIRCodeGenLoop assertion error: neuronxcc/starfish/penguin/targets/codegen/BirCodeGenLoop.py:1138: - Please open a support ticket at https://github.com/aws-n
RESULT: BUG REPRODUCED (compiler error)

$ python run.py index_put 64
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=index_put N=64
  cpu loss      4.882299
  eager loss    4.882300
  compiled: [NCC_IBCG901] BIRCodeGenLoop assertion error: neuronxcc/starfish/penguin/targets/codegen/BirCodeGenLoop.py:1138: - Please open a support ticket at https://github.com/aws-n
RESULT: BUG REPRODUCED (compiler error)

$ python run.py index_put 128
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=index_put N=128
  cpu loss      5.570417
  eager loss    5.570417
  compiled loss 5.570417, max grad diff 1.2e-09
RESULT: compiles and matches

$ python run.py index_put 512
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=index_put N=512
  cpu loss      6.969817
  eager loss    6.969816
  compiled loss 6.969816, max grad diff 3.2e-10
RESULT: compiles and matches

$ python run.py eye 8
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=eye N=8
  cpu loss      2.828416
  eager loss    2.828417
  compiled loss 2.828417, max grad diff 1.6e-08
RESULT: compiles and matches

$ python run.py eye 64
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
mask=eye N=64
  cpu loss      4.882299
  eager loss    4.882300
  compiled loss 4.882300, max grad diff 1.7e-09
RESULT: compiles and matches
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1075](https://github.com/aws-neuron/torch-neuronx/issues/1075).

Author: Hokin Deng · License: Apache-2.0
