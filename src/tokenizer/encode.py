"""Encode text with a locally trained SentencePiece tokenizer."""

import argparse
from pathlib import Path


def encode_text(model_path: str | Path, text: str) -> list[int]:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("sentencepiece is required in the execution environment") from exc
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    return list(processor.encode(text, out_type=int))


def encode_file(
    model_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
) -> list[int]:
    """Read UTF-8 text and write its IDs as UTF-8, space-separated integers."""
    with Path(input_path).open("r", encoding="utf-8", newline="") as source:
        text = source.read()
    token_ids = encode_text(model_path, text)
    with Path(output_path).open("w", encoding="utf-8", newline="") as destination:
        destination.write(" ".join(map(str, token_ids)))
    return token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local SentencePiece .model file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="Text to encode")
    source.add_argument("--input-file", help="UTF-8 text file to encode")
    parser.add_argument("--output-file", help="Write space-separated IDs to a UTF-8 file")
    args = parser.parse_args()
    if args.input_file:
        if not args.output_file:
            parser.error("--output-file is required with --input-file")
        encode_file(args.model, args.input_file, args.output_file)
    else:
        token_ids = encode_text(args.model, args.text)
        result = " ".join(map(str, token_ids))
        if args.output_file:
            with Path(args.output_file).open("w", encoding="utf-8", newline="") as destination:
                destination.write(result)
        else:
            print(result)


if __name__ == "__main__":
    main()
