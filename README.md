# BAC IA

A multilingual AI model built from scratch.

Languages:
- Arabic
- English
- French

Architecture:
Decoder-only Transformer.

Framework:
PyTorch.

Target size:
50 Million Parameters.

Training:
Free cloud GPU environments.

All model weights must start from random initialization.
No pretrained model weights are allowed.

## Model tests

Run the tests in a Python environment with PyTorch and pytest installed (for
example, a cloud GPU notebook). From the repository root, run:

```bash
python -m pytest -q
```

The small test configuration is `configs/model_test.json`; the approximately
50M parameter configuration is `configs/model_50m.json`. The model code does
not download weights or load a pretrained checkpoint.
