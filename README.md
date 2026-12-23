# Dory2.0-4B-quant

Code and measurements behind [Nemotron-Labs-Dory2.0-4B-2.7G-DMix-Q4_K_M.gguf](https://huggingface.co/Me-Daniel/Nemotron-Labs-Dory2.0-4B-2.7GB-GGUF), a 2.7 GB GGUF of NVIDIA's looped language model [Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). This is a community quantization, not an NVIDIA release. How to run the file is on its model page.

On replies the model writes itself, the file has 50% less KL to the BF16 original than a standard Q4_K_M of the same size (held-out text, 2 loops).

## Results

In [results/v1](results/v1); the file is called `D1` there.

| Path | What it holds |
|---|---|
| `comparison.tsv` | KL against three files of the same size on five held-out sets. G is the geometric mean over chunks of this file's KL divided by the other's, with a 95% bootstrap interval |
| `kl.tsv` | mean KL over all scored tokens, agreement on the top token, file size and GPU bytes |
| `bench/` | every answer in the task check: tool calls (200), JSON (60), maths (60) |
| `stability/` | which long greedy replies got stuck repeating, at 2 and 4 loops |
| `footprint-D1.txt` | GPU memory and speed at 1, 2 and 4 loops on an Apple M5 Pro |
| `headers/` | every tensor's type and size, read from the files |

The two rows of model-written sets in `comparison.tsv` count only the tokens the model wrote. `kl.tsv` also counts the prompts, so its numbers differ.

## Scripts

They need macOS, a Python environment in `.venv` (numpy, transformers, huggingface_hub, pyarrow, jsonschema) and NVIDIA's BF16 GGUF in `models/`. The test texts are not included.

| Script | What it does |
|---|---|
| `build-llama.sh` | builds the llama.cpp revision NVIDIA's card points to, with the two patches in `patches/` |
| `imatrix.sh` | importance matrix at 2 loops, from your own `data/calib.txt` |
| `build.sh` | builds the file from the layout in `configs/D1.tt` |
| `mset.py` | writes the chat and tool-call test sets with the BF16 model |
| `score.sh`, `heldout.sh` | KL against the BF16 model |
| `kld_roles.py`, `gstat.py` | paired comparison of two files with intervals |
| `stability.sh`, `footprint.sh`, `bench.py` | repetition check, memory and speed, task check |

`patches/0001` prints the KL per chunk in `llama-perplexity`. `patches/0003` stops `llama-imatrix` from crashing on Dory's graph.

The model and the files made from it are under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).
