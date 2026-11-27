"""RAYPHER-CHESS-V1.0: Pure-Rust Hugging Face WordLevel Board Tokenizer."""

import os
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import Replace, Sequence
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

# Enable Rust Rayon threadpool across all M5 performance/efficiency cores
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Exact 13-token piece vocabulary (0=empty, 1..6=White, 7..12=Black)
PIECE_VOCAB: dict[str, int] = {
    ".": 0,
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}

DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parent / "tokenizer" / "chess_board_tokenizer.json"


def build_rust_board_tokenizer(save_path: str | Path = DEFAULT_TOKENIZER_PATH) -> Tokenizer:
    """Build and save a zero-BPE, fixed-64-square Hugging Face Rust tokenizer."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(WordLevel(vocab=PIECE_VOCAB, unk_token="."))

    # 100% Rust-executed FEN board expansion (expects only the board field of FEN)
    tok.normalizer = Sequence([
        Replace("/", ""),
        Replace("8", "........"),
        Replace("7", "......."),
        Replace("6", "......"),
        Replace("5", "....."),
        Replace("4", "...."),
        Replace("3", "..."),
        Replace("2", ".."),
        Replace("1", "."),
    ])

    # Split every single character into an isolated token inside Rust
    tok.pre_tokenizer = Split(pattern="", behavior="isolated")
    tok.no_padding()
    tok.no_truncation()

    tok.save(str(save_path))
    return tok


def load_hf_fast_tokenizer(tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH) -> PreTrainedTokenizerFast:
    """Wrap the serialized Rust tokenizer in Transformers v5 PreTrainedTokenizerFast."""
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path),
        unk_token=".",
        model_max_length=64,
        clean_up_tokenization_spaces=False,
    )


if __name__ == "__main__":
    tok = build_rust_board_tokenizer()
    fast_tok = load_hf_fast_tokenizer()
    sample = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert len(ids) == 64, f"Expected 64 tokens, got {len(ids)}"
    assert max(ids) <= 12
    print(f"Saved Rust tokenizer -> {DEFAULT_TOKENIZER_PATH}")
    print(f"Transformers v5 fast wrapper vocab_size={fast_tok.vocab_size}, sample_len={len(ids)}")
