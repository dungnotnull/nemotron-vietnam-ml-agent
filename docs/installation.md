# Installation

## System requirements

- Python 3.10 or newer (3.12 recommended).
- ~2 GB free for the dataset cache (`DATA_DIR`).
- Optional: NVIDIA GPU with CUDA 12.x for GPU acceleration.
- Optional: API keys for Claude, OpenAI, or a local Ollama instance.

## Option A — From source (recommended for development)

```bash
git clone https://github.com/nemotron-vietnam/nemotron-vietnam-ml.git
cd nemotron-vietnam-ml

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pre-commit install

cp config/.env.example .env       # then edit if you have API keys
```

Verify the install:

```bash
nemotron-vietnam-ml --help
pytest -q
```

## Option B — From PyPI

```bash
pip install nemotron-vietnam-ml
```

## Option C — With GPU support

```bash
pip install "nemotron-vietnam-ml[gpu]"
```

This pulls `torch` built for CUDA and `faiss-gpu`. The orchestrator
auto-detects CUDA via `torch.cuda.is_available()` and moves loaded
models to `cuda:0` automatically.

## Verifying the install

```python
import agent
print(agent.__version__)
```

Run the offline smoke test (no API keys required):

```bash
nemotron-vietnam-ml dialogue -m "Xin chào, bạn khỏe không?"
```

If everything is wired correctly, you will see a fallback persona
response. The orchestrator log line will note when the heuristic
fallback is in use.
