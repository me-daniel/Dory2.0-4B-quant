# Dory2.0-4B-quant

Scripts and measurements for the 2.7 GB file in [NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF](https://huggingface.co/Me-Daniel/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), a GGUF of NVIDIA's looped language model [Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). This is a community quantization, not an NVIDIA release.

The model page has the downloads, how to run them, and the results for both files, including the 3.0 GB one.

On replies the model writes itself, the 2.7 GB file has 50% less KL to the BF16 original than a standard Q4_K_M of the same size (held-out text, 2 loops).

## Results

[results/v1](results/v1) holds the measurements behind the 2.7 GB file, which is called `D1` there: KL against files of the same size (`comparison.tsv`, `kl.tsv`), every answer in the task check (`bench/`), the repetition check (`stability/`) and GPU memory (`footprint-D1.txt`). The speeds in that last file come from an early single run. The model page has the current ones.

`comparison.tsv` counts only the tokens the model wrote in the two chat and tool-call sets. `kl.tsv` also counts the prompts, so its numbers differ.

## Scripts

They need macOS, a Python environment in `.venv` (numpy, transformers, huggingface_hub, pyarrow, jsonschema) and NVIDIA's BF16 GGUF in `models/`. `scripts/build-llama.sh` builds the llama.cpp revision they use. Each script says at the top what it does and how to call it. The test texts are not included.

The model and the files made from it are under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).
