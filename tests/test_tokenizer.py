import pytest

sentencepiece = pytest.importorskip("sentencepiece")

from src.tokenizer.config import TokenizerConfig
from src.tokenizer.decode import decode_file
from src.tokenizer.decode import decode_ids
from src.tokenizer.encode import encode_file
from src.tokenizer.encode import encode_text
from src.tokenizer.train import train_tokenizer


@pytest.fixture(scope="module")
def tokenizer_model(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tokenizer")
    corpus = directory / "corpus.txt"
    lines = [
        "السَّلَامُ عَلَيْكُمْ، كيف حالك؟ هذا اختبار عربي مع لهجات مختلفة.",
        "Hello, how are you? This is an English tokenizer round-trip test.",
        "Bonjour, comment allez-vous ? Voici un test français avec accents é è ç.",
        "<|user|>Bonjour!<|assistant|>أهلاً وسهلاً!<|system|>",
        "Emoji and uncommon text: 🙂 café नमस्ते 漢字",
    ]
    corpus.write_text("\n".join(lines * 20) + "\n", encoding="utf-8")
    config = TokenizerConfig(
        vocab_size=400,
        hard_vocab_limit=False,
        seed_sentencepiece_size=1000,
    )
    prefix = directory / "model"
    model_path = train_tokenizer([corpus], prefix, config)
    return model_path


@pytest.mark.parametrize(
    "text",
    [
        "السَّلَامُ عَلَيْكُمْ، كيف الحال؟",
        "Hello, how are you?",
        "Bonjour, ça va ? Très bien, merci.",
    ],
)
def test_multilingual_encode_decode_round_trip(tokenizer_model, text):
    token_ids = encode_text(tokenizer_model, text)
    assert token_ids
    assert decode_ids(tokenizer_model, token_ids) == text


def test_user_defined_special_tokens_round_trip(tokenizer_model):
    text = "<|user|>Hi<|assistant|>مرحباً<|system|>"
    token_ids = encode_text(tokenizer_model, text)
    processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_model))
    for symbol in ("<|user|>", "<|assistant|>", "<|system|>"):
        assert processor.piece_to_id(symbol) in token_ids
    assert decode_ids(tokenizer_model, token_ids) == text


def test_user_defined_special_token_ids_are_stable(tokenizer_model):
    processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_model))
    assert processor.piece_to_id("<unk>") == 0
    assert processor.piece_to_id("<s>") == 1
    assert processor.piece_to_id("</s>") == 2
    assert processor.piece_to_id("<pad>") == 3
    assert processor.piece_to_id("<|user|>") == 4
    assert processor.piece_to_id("<|assistant|>") == 5
    assert processor.piece_to_id("<|system|>") == 6


@pytest.mark.parametrize(
    "text",
    [
        "السَّلَامُ عَلَيْكُمْ، أَهْلًا وَسَهْلًا!",
        "  spaces  repeated  ",
        "  leading and trailing spaces  ",
    ],
)
def test_unicode_and_whitespace_round_trip(tokenizer_model, text):
    assert decode_ids(tokenizer_model, encode_text(tokenizer_model, text)) == text


def test_arabic_english_french_mixed_round_trip(tokenizer_model):
    text = "السَّلَامُ hello, bonjour, ça va ?"
    assert decode_ids(tokenizer_model, encode_text(tokenizer_model, text)) == text


def test_byte_fallback_round_trip_for_unseen_character(tokenizer_model):
    text = "unseen private-use character: \ue000"
    token_ids = encode_text(tokenizer_model, text)
    processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_model))
    assert processor.unk_id() not in token_ids
    assert decode_ids(tokenizer_model, token_ids) == text


def test_utf8_file_encode_decode_round_trip(tokenizer_model, tmp_path):
    source = tmp_path / "input.txt"
    ids_file = tmp_path / "tokens.txt"
    decoded_file = tmp_path / "decoded.txt"
    text = "  السَّلَامُ Hello, bonjour !  "
    with source.open("w", encoding="utf-8", newline="") as output:
        output.write(text)
    encode_file(tokenizer_model, source, ids_file)
    decode_file(tokenizer_model, ids_file, decoded_file)
    with decoded_file.open("r", encoding="utf-8", newline="") as output:
        assert output.read() == text


def test_config_keeps_arabic_characters_unormalized():
    config = TokenizerConfig.from_json("configs/tokenizer.json")
    assert config.normalization_rule_name == "identity"
    assert config.byte_fallback
    assert config.vocab_size == 24_000


def test_training_manifest_records_config_and_input_hash(tokenizer_model):
    manifest_path = tokenizer_model.with_suffix(".training.json")
    assert manifest_path.is_file()
    manifest = manifest_path.read_text(encoding="utf-8")
    assert '"tokenizer_config"' in manifest
    assert '"sha256"' in manifest
