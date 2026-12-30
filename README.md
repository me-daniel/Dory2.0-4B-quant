# Dory2.0-4B-quant

[Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) is a small NVIDIA language model that can run its middle layers several times for each token, and at 8.2 GB it is too big for many small machines. This project shrinks it to a 2.7 GB GGUF file for llama.cpp that stays closer to the original than a standard file of the same size.

The repo holds the scripts and measurements for the first version of that file, from 23 December 2026. The [model page](https://huggingface.co/Me-Daniel/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) has the current files, how to run them and their results. The current 2.7 GB file was made differently, and these scripts don't build it. This is a community project, not an NVIDIA release.

## Results of the first version

| | First version | Standard Q4_K_M | Original | Source |
|---|---:|---:|---:|---|
| Size | 2.69 GB | 2.69 GB | 8.24 GB | [kl.tsv](results/v1/kl.tsv), [ref-bf16.txt](results/v1/headers/ref-bf16.txt) |
| Drift from the original (KL divergence, lower is closer) | 0.0062 | 0.0122 | 0 | [comparison.tsv](results/v1/comparison.tsv) |
| Tool calls solved, of 200 (BFCL simple) | 183 | 181 | 182 | [bench/](results/v1/bench) |
| Maths problems solved, of 60 (GSM8K) | 55 | 57 | 55 | [bench/](results/v1/bench) |
| JSON replies that fit the schema, of 60 | 52 | 53 | 55 | [bench/](results/v1/bench) |

- The first version has half the drift of the standard file: 50% less, with a 95% interval of 47% to 52%. It was measured on replies the original wrote to 42 prompts that played no part in choosing the file, with two loops.
- The task tests are too small to tell the three files apart. Lower drift did not show up as more solved tasks.
- The size of the original counts its tensors only.

The first version is called `D1` in the result files. `results/v1` also has the drift on other kinds of text, a check for replies that repeat themselves (`stability/`) and the GPU memory use (`footprint-D1.txt`). The speeds in that last file come from an early single run.

## How it works

The scripts in the order they run:

1. `build-llama.sh` builds NVIDIA's fork of llama.cpp with two small patches from `patches/`.
2. `mset.py` lets the original write replies to a fixed set of prompts. Half of them choose between files, the other half is kept for the final numbers.
3. `imatrix.sh` measures which weights matter most.
4. `build.sh` makes a file from a layout, a list that gives every tensor its number of bits. The first version's layout is `configs/D1.tt`.
5. `score.sh` measures how far a file drifts from the original. `kld_roles.py` narrows that to the tokens the model wrote itself, and `gstat.py` compares two files with a 95% interval.
6. `heldout.sh` runs the final scoring once per finished file.
7. `bench.py` runs the task tests, `stability.sh` looks for replies that repeat, and `footprint.sh` measures memory and speed.

Each script says at the top what it does and how to call it.

## Running it

The scripts were only used on a Mac with Apple silicon. They need NVIDIA's BF16 GGUF in `models/` and a Python environment in `.venv` with numpy, transformers, huggingface_hub, gguf, pyarrow and jsonschema. The IFEval task in `bench.py` also needs Google's checker with absl-py, immutabledict, langdetect and nltk.

The calibration text, the test texts and the benchmark data are not included, so the numbers can't be reproduced from this repo alone. `bench.py` lists the public datasets it uses.

## License

The scripts and patches are under the [MIT license](LICENSE). The patches change llama.cpp, which is MIT-licensed too. The model and the files made from it are under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).
