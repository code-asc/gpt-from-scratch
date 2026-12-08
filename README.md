# gpt-from-scratch

A GPT-style language model written from scratch in PyTorch and trained on your own text. It uses the GPT-2 tokenizer. The model follows Andrej Karpathy's ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) and scales it up to about 81M parameters.

## Model

| Setting | Value |
|---|---|
| Layers | 6 |
| Embedding size | 768 |
| Attention heads | 8 (head size 96) |
| Context length | 256 tokens |
| Vocabulary | 50,257 (GPT-2 tokenizer) |
| Dropout | 0.2 |
| Parameters | ~81.3M |

Each block applies masked multi-head self-attention, then a feed-forward layer. Both use pre-LayerNorm and residual connections. The token embedding and the output layer share one weight table, as in GPT-2.

## Files

| File | What it does |
|---|---|
| `main.py` | Training script: tokenizes the data, trains, saves checkpoints, and prints a sample |
| `model.py` | The model (`GPTLanguageModel`) and its settings (`GPTConfig`) |
| `loader.py` | Streams `(input, target)` batches from a token `.bin` file through a memory map, so the dataset never has to fit in RAM |
| `maketoken.py` | Turns a text file into a `.bin` file of GPT-2 token ids |
| `gpt.py` | An earlier single-file version of the model and training loop. It always trains from scratch. |

## Setup

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Training uses an NVIDIA GPU (CUDA) if there is one, then Apple Silicon (MPS), then the CPU.

## Data

Put two text files in `datasets/`:

```
datasets/train.txt
datasets/val.txt
```

Separate documents with `<|endoftext|>`. On the first run, `main.py` tokenizes them into `train.bin` and `val.bin`, storing each token as a `uint16`. Later runs reuse those files. If you change the text files, delete the `.bin` files so they get rebuilt.

## Train

```bash
uv run main.py
```

Every 500 steps the script prints the train and validation loss. When training finishes, it prints 300 tokens of generated text, starting from `<|endoftext|>`.

To change the training or model settings, edit the variables at the top of `main.py` (`batch_size`, `block_size`, `max_iters`, `learning_rate`, and the `GPTConfig` values). A longer context needs a lot more memory: `block_size = 1024` with a batch size of 32 needs tens of GB, which is more than most Macs have.

## Checkpoints and resuming

`main.py` writes two files:

- **`ckpt.pt`**: the weights, the optimizer state and the step number, saved every 500 steps.
- **`gpt.pt`**: the weights only, saved at the end of training.

When it starts, `main.py` resumes from `ckpt.pt` if that file exists. If there's only `gpt.pt`, it starts from those weights with a fresh optimizer. Otherwise it starts from random weights. To always start from scratch, set `resume = False`.

`max_iters` is the total number of training steps, not the number for each run. To train further after a run has finished, raise `max_iters`.

A checkpoint only loads into a model with the same `GPTConfig`. If the settings don't match, `main.py` stops with an error.

`.pt`, `.bin` and `datasets/` are listed in `.gitignore`, so they never get committed.

## Generate text from saved weights

```python
import torch
from transformers import AutoTokenizer
from model import GPTConfig, GPTLanguageModel

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = GPTLanguageModel(GPTConfig())   # must match the settings used in training
model.load_state_dict(torch.load("gpt.pt", map_location="cpu"))
model.eval()

prompt = torch.tensor([tok.encode("The history of")])
print(tok.decode(model.generate(prompt, max_new_tokens=200)[0].tolist()))
```
