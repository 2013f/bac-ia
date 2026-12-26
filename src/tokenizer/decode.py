"""Decode token IDs with a locally trained SentencePiece tokenizer."""

import argparse
from pathlib import Path


def decode_ids(model_path: str | Path, token_ids: list[int]) -> str:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("sentencepiece is required in the execution environment") from exc
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    return processor.decode(token_ids)


def decode_file(
    model_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
) -> str:
    """Read space-separated IDs and write decoded text as UTF-8."""
    with Path(input_path).open("r", encoding="utf-8", newline="") as source:
        token_ids = [int(value) for value in source.read().split()]
    text = decode_ids(model_path, token_ids)
    with Path(output_path).open("w", encoding="utf-8", newline="") as destination:
        destination.write(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local SentencePiece .model file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("token_ids", nargs="*", type=int, help="Encoded integer IDs")
    source.add_argument("--input-file", help="UTF-8 file containing space-separated IDs")
    parser.add_argument("--output-file", help="Write decoded text to a UTF-8 file")
    args = parser.parse_args()
    if args.input_file:
        if not args.output_file:
            parser.error("--output-file is required with --input-file")
        decode_file(args.model, args.input_file, args.output_file)
    else:
        text = decode_ids(args.model, args.token_ids)
        if args.output_file:
            with Path(args.output_file).open("w", encoding="utf-8", newline="") as destination:
                destination.write(text)
        else:
            print(text, end="")


if __name__ == "__main__":
    main()
