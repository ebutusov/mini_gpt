# mini-GPT

A small, heavily commented GPT in PyTorch, built for learning how GPT works.
It trains on Shakespeare (or any text file) at the character level, and a
10.7M-parameter model trains in about 3 minutes on a modern GPU.

The Shakespeare model writes Shakespeare-*shaped* text that rarely makes sense.
For coherent English sentences, train on **TinyStories** with GPT-2's sub-word
tokenizer instead: about 30 minutes on an RTX 5080 (see
[WALKTHROUGH.md, Part 5](WALKTHROUGH.md#part-5-getting-real-sentences-tinystories)).

Start with **[WALKTHROUGH.md](WALKTHROUGH.md)**. It explains every part of the
model step by step and covers how to train it and how to use it.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install numpy tiktoken

.venv\Scripts\python prepare.py          # download and encode the data
.venv\Scripts\python train.py            # train (add --preset tiny on a CPU)
.venv\Scripts\python sample.py --prompt "ROMEO:"
```

TinyStories (a ~2.2 GB download):

```powershell
.venv\Scripts\python prepare.py --dataset tinystories
.venv\Scripts\python train.py --preset tinystories
.venv\Scripts\python sample.py --ckpt out_tinystories\ckpt.pt
```

| File | What it does |
|---|---|
| `prepare.py` | Tokenizers (character-level and GPT-2 BPE) and data preparation |
| `model.py` | The GPT model: embeddings, causal self-attention, MLP, blocks, generation |
| `train.py` | The training loop |
| `sample.py` | Text generation from a trained checkpoint |
