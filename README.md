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

## Tokenizer

BAC IA uses a SentencePiece Unigram tokenizer with a 24,000-piece vocabulary,
including reserved and user-defined special tokens and the 256 byte fallback
pieces. Its `identity` normalizer preserves Arabic diacritics and distinct
Arabic letters. Whitespace cleanup is disabled to preserve spaces.

Keep UTF-8 training corpora outside the source tree. Use one sentence or text
segment per line, and pass local corpus files explicitly. In a cloud Python
environment with SentencePiece installed, run from the repository root:

```bash
python -m src.tokenizer.train \
  --config configs/tokenizer.json \
  --input /path/to/arabic.txt \
  --input /path/to/english.txt \
  --input /path/to/french.txt \
  --model-prefix /path/to/output/bac_ia_tokenizer
```

Training writes `.model`, `.vocab`, `.training.json`, and `.config.json` files
under the output prefix. The manifest records the full settings, SentencePiece
version, and SHA-256 digests of the input files. A fixed one-thread run with
input shuffling disabled improves reproducibility; use the same corpus bytes
and SentencePiece version to reproduce the artifact. Importing the package
does not train a tokenizer or download data.

Encode and decode with a locally created model:

```bash
python -m src.tokenizer.encode /path/to/output/bac_ia_tokenizer.model "Bonjour !"
python -m src.tokenizer.decode /path/to/output/bac_ia_tokenizer.model 123 456
```

Run only the tokenizer tests in a Python environment with SentencePiece and
pytest installed; this command does not require PyTorch:

```bash
python -m pytest -q tests/test_tokenizer.py
```

Run the model tests separately in an environment with PyTorch and pytest:

```bash
python -m pytest -q tests/test_transformer.py
```

For the full project test suite, install both projects' test dependencies in
the cloud environment and run:

```bash
python -m pytest -q
```

To encode or decode UTF-8 files, use `--input-file` and `--output-file`:

```bash
python -m src.tokenizer.encode /path/to/bac_ia_tokenizer.model \
  --input-file /path/to/input.txt --output-file /path/to/token_ids.txt
python -m src.tokenizer.decode /path/to/bac_ia_tokenizer.model \
  --input-file /path/to/token_ids.txt --output-file /path/to/decoded.txt
```
