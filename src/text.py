"""Tokenisation, vocabulary, GloVe and Hugging Face tokenizer helpers.

This module is the "glue" between the frozen parquet splits produced by
:mod:`src.data` and the two encoders in :mod:`src.models`:

* the BiLSTM baseline needs a word-level vocabulary built **from the training
  split only**, integer ids padded to a fixed ``max_len``, and -- optionally -- a
  GloVe 6B.100d embedding matrix aligned row-for-row with that vocabulary;
* DistilBERT needs the checkpoint's own WordPiece tokenizer.

Design rules
------------
1. **Train-only statistics.**  :func:`build_vocab` is only ever called with the
   90% training split, so no dev/test token ever influences the vocabulary.
2. **Case handling is explicit.**  ``src.data.clean`` deliberately preserves
   case because BERT needs it.  Everything here that feeds the LSTM takes
   ``lower=True`` by default, which matches the uncased nature of
   ``glove.6B.100d`` (its words are all lower-case).  BERT paths must pass
   ``lower=False`` -- they do not go through this tokenizer at all.
3. **Padding is id 0.**  Both models treat row 0 as padding (``BiLSTMTox`` uses
   ``nn.Embedding(..., padding_idx=0)`` and both use the attention mask), so
   ``<pad>`` is pinned to id 0 and ``<unk>`` to id 1.
4. **Determinism.**  Vocabulary order is ``(-frequency, token)``, i.e. fixed for
   a fixed input, and out-of-vocabulary GloVe rows are initialised from a seeded
   RNG.

Public API
----------
>>> from src.text import (build_vocab, encode, load_glove, tokenize,
...                       load_hf_tokenizer, encode_hf)
>>> vocab = build_vocab(train_df["text"], min_freq=2)
>>> ids, mask = encode(dev_df["text"], vocab, max_len=256)
>>> emb, stats = load_glove("data/glove/glove.6B.100d.txt", vocab, embed_dim=100)

>>> tok = load_hf_tokenizer("distilbert-base-uncased")
>>> ids, mask = encode_hf(dev_df["text"], tok, max_len=256)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "PAD_TOKEN",
    "UNK_TOKEN",
    "PAD_ID",
    "UNK_ID",
    "tokenize",
    "build_vocab",
    "encode",
    "save_vocab",
    "load_vocab",
    "load_glove",
    "load_hf_tokenizer",
    "encode_hf",
]

# --------------------------------------------------------------------------- #
# Special tokens
# --------------------------------------------------------------------------- #
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

DEFAULT_MIN_FREQ = 2
DEFAULT_VOCAB_MAX_SIZE = 200_000
DEFAULT_MAX_LEN = 256
DEFAULT_EMBED_DIM = 100

# A "word" is a run of alphanumerics, optionally with internal apostrophes
# ("don't", "90's"), or any single non-space character (punctuation, emoji...).
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*|[^\sA-Za-z0-9]")


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def tokenize(text: str, lower: bool = True) -> list[str]:
    """Split one comment into word/punctuation tokens.

    Parameters
    ----------
    text:
        The cleaned comment (``src.data.clean`` output).
    lower:
        Case-fold the tokens.  ``True`` (default) is required for the LSTM
        because GloVe 6B.100d is uncased; keep ``False`` only if a cased
        embedding matrix is used.

    Returns
    -------
    list of str
        Empty list for empty/``None`` input.
    """
    if not isinstance(text, str) or not text:
        return []
    if lower:
        text = text.lower()
    return _WORD_RE.findall(text)


def _iter_tokens(texts: Iterable[str], lower: bool) -> Iterable[list[str]]:
    for text in texts:
        yield tokenize(text, lower=lower)


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
def build_vocab(
    texts: Iterable[str],
    min_freq: int = DEFAULT_MIN_FREQ,
    *,
    lower: bool = True,
    max_size: int | None = DEFAULT_VOCAB_MAX_SIZE,
) -> dict[str, int]:
    """Build a token -> id vocabulary from the **training** texts.

    Ids 0 and 1 are always ``<pad>`` and ``<unk>``.  Every other token gets an
    id ordered by descending frequency, ties broken alphabetically, so the
    mapping is a pure function of the input texts.

    Parameters
    ----------
    texts:
        Training comments (the 90% split -- never dev or test).
    min_freq:
        Minimum document frequency for a token to be kept.  Tokens that occur
        fewer times are encoded as ``<unk>``.
    lower:
        Case-fold before counting (must match :func:`encode` and the GloVe
        matrix).
    max_size:
        Optional cap on the number of *non-special* tokens; the most frequent
        ones win.  ``None`` means "no cap".

    Returns
    -------
    dict[str, int]
        Token to contiguous id, insertion-ordered (so ``list(vocab)`` is the
        embedding-matrix row order).
    """
    min_freq = max(1, int(min_freq))
    counts: Counter[str] = Counter()
    for tokens in _iter_tokens(texts, lower):
        counts.update(tokens)

    ranked = sorted(
        ((token, count) for token, count in counts.items() if count >= min_freq),
        key=lambda item: (-item[1], item[0]),
    )
    if max_size is not None and max_size > 0:
        ranked = ranked[: int(max_size)]

    vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for token, _ in ranked:
        vocab[token] = len(vocab)
    return vocab


def save_vocab(vocab: Mapping[str, int], path: str | Path) -> Path:
    """Write a vocabulary as JSON (token order == id order)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(vocab.items(), key=lambda item: item[1])
    ids = [index for _, index in ordered]
    if ids != list(range(len(ordered))):
        raise ValueError("vocabulary ids must be contiguous starting at 0")
    payload = {
        "pad_token": PAD_TOKEN,
        "unk_token": UNK_TOKEN,
        "tokens": [token for token, _ in ordered],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_vocab(path: str | Path) -> dict[str, int]:
    """Load a vocabulary written by :func:`save_vocab`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens: list[str] = payload["tokens"]
    vocab = {token: index for index, token in enumerate(tokens)}
    if vocab.get(PAD_TOKEN) != PAD_ID or vocab.get(UNK_TOKEN) != UNK_ID:
        raise ValueError(
            f"{path}: expected {PAD_TOKEN!r} at id {PAD_ID} and "
            f"{UNK_TOKEN!r} at id {UNK_ID}"
        )
    return vocab


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def encode(
    texts: Sequence[str],
    vocab: Mapping[str, int],
    max_len: int = DEFAULT_MAX_LEN,
    *,
    lower: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenise, map to ids, truncate and right-pad to ``max_len``.

    Parameters
    ----------
    texts:
        Comments to encode.
    vocab:
        Mapping produced by :func:`build_vocab`.
    max_len:
        Fixed sequence length.  Longer comments are truncated (the tail is
        dropped); shorter ones are padded with :data:`PAD_ID`.
    lower:
        Must match the flag used to build ``vocab``.

    Returns
    -------
    (input_ids, attention_mask)
        Two ``int64`` arrays of shape ``[len(texts), max_len]``: ids with
        :data:`PAD_ID` padding, and a 1/0 mask of the real tokens.
    """
    max_len = int(max_len)
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len!r}")

    n = len(texts)
    input_ids = np.full((n, max_len), PAD_ID, dtype=np.int64)
    attention_mask = np.zeros((n, max_len), dtype=np.int64)
    unk_id = int(vocab.get(UNK_TOKEN, UNK_ID))

    for row, text in enumerate(texts):
        tokens = tokenize(text, lower=lower)
        if not tokens:
            continue
        length = min(len(tokens), max_len)
        # dict.get is fine here: the vocabulary is a plain dict for the LSTM.
        input_ids[row, :length] = [
            vocab.get(token, unk_id) for token in tokens[:length]
        ]
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


# --------------------------------------------------------------------------- #
# GloVe
# --------------------------------------------------------------------------- #
def load_glove(
    path: str | Path,
    vocab: Mapping[str, int],
    embed_dim: int = DEFAULT_EMBED_DIM,
    *,
    init_seed: int = 42,
    init_std: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse a GloVe text file into an embedding matrix aligned to ``vocab``.

    Only vectors for vocabulary tokens are kept (the rest of the 400k-word file
    is skipped), which keeps the matrix at ``len(vocab) x embed_dim``.
    Matching is case-insensitive: the file's ``Word`` is lower-cased and looked
    up in the (already lower-cased) vocabulary, as the LSTM text is lower-cased
    before tokenisation.

    Rows are initialised as follows:

    * ``<pad>`` (id 0) stays all zeros, matching ``padding_idx=0``;
    * ``<unk>`` (id 1) is the mean of the vectors that were found, so rare
      words land near the centre of the embedding space rather than at random;
    * every other token without a GloVe vector gets ``N(0, init_std)`` noise
      from a seeded RNG, so runs are reproducible.

    Parameters
    ----------
    path:
        Path to e.g. ``glove.6B.100d.txt`` (whitespace-separated: word then
        ``embed_dim`` floats).
    vocab:
        Mapping produced by :func:`build_vocab`.
    embed_dim:
        Expected vector width; a mismatch with the file is an error.
    init_seed, init_std:
        Seeded normal initialisation for tokens missing from GloVe.

    Returns
    -------
    (matrix, stats)
        ``matrix`` is ``float32`` of shape ``[len(vocab), embed_dim]`` and
        ``stats`` is a JSON-serialisable coverage report.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}")

    embed_dim = int(embed_dim)
    size = len(vocab)
    if size <= 0:
        raise ValueError("vocab must not be empty")

    # Case-insensitive lookup: file word (lower-cased) -> vocabulary id.
    lookup: dict[str, int] = {}
    for token, index in vocab.items():
        lookup.setdefault(token.lower(), int(index))

    matrix = np.zeros((size, embed_dim), dtype=np.float32)
    wanted = len(lookup)
    found_ids: list[int] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            word = parts[0]
            index = lookup.get(word.lower())
            if index is None:
                continue
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError as exc:  # pragma: no cover - malformed file
                raise ValueError(f"{path}:{line_no}: non-numeric vector") from exc
            if vector.size != embed_dim:
                raise ValueError(
                    f"{path}:{line_no}: {word!r} has {vector.size} dims, "
                    f"expected {embed_dim}"
                )
            matrix[index] = vector
            found_ids.append(index)

    found_mask = np.zeros(size, dtype=bool)
    found_mask[found_ids] = True
    found_mask[[PAD_ID, UNK_ID]] = True

    rng = np.random.default_rng(int(init_seed))
    noise = rng.normal(0.0, float(init_std), size=(size, embed_dim)).astype(np.float32)
    missing = ~found_mask
    matrix[missing] = noise[missing]

    real_ids = [i for i in found_ids if i not in (PAD_ID, UNK_ID)]
    matrix[PAD_ID] = 0.0
    if real_ids:
        matrix[UNK_ID] = matrix[real_ids].mean(axis=0)
    else:  # nothing matched at all -- keep <unk> at the origin
        matrix[UNK_ID] = 0.0

    n_missing = int(missing.sum())
    stats = {
        "path": str(path),
        "embed_dim": embed_dim,
        "vocab_size": size,
        "tokens_looked_up": wanted,
        "tokens_found": int(len(set(found_ids)) - 2),
        "tokens_missing": n_missing,
        "coverage_of_vocab": round(1.0 - n_missing / max(size, 1), 6),
        "oov_init": f"N(0, {init_std}) seed={int(init_seed)}",
    }
    return matrix, stats


# --------------------------------------------------------------------------- #
# Hugging Face tokenizer
# --------------------------------------------------------------------------- #
def load_hf_tokenizer(model_name: str = "distilbert-base-uncased") -> Any:
    """Load the fast tokenizer that belongs to ``model_name``.

    Imported lazily so that the LSTM path (and this module's unit tests) do not
    require ``transformers``.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def encode_hf(
    texts: Sequence[str], tokenizer: Any, max_len: int = DEFAULT_MAX_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize with a Hugging Face tokenizer, truncating/padding to ``max_len``.

    Case is **not** folded: BERT-family checkpoints such as
    ``distilbert-base-uncased`` do their own normalisation (they lower-case
    internally), so the raw cleaned text is passed through unchanged.

    Returns
    -------
    (input_ids, attention_mask)
        ``int64`` arrays of shape ``[len(texts), max_len]``.  Padding id is 0,
        matching :class:`src.train.TextDataset` and the LSTM path.
    """
    max_len = int(max_len)
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len!r}")

    encoded = tokenizer(
        list(texts),
        max_length=max_len,
        truncation=True,
        padding="max_length",
        return_tensors="np",
    )
    input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
    attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
    if input_ids.shape != attention_mask.shape:
        raise ValueError(
            f"tokenizer returned {input_ids.shape} ids but "
            f"{attention_mask.shape} mask"
        )
    return input_ids, attention_mask


# --------------------------------------------------------------------------- #
# Self-check / demo CLI
# --------------------------------------------------------------------------- #
def _demo(argv: Sequence[str] | None = None) -> int:
    """Tiny offline self-check: tokenizer, vocab, encode and GloVe parsing."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--glove",
        type=Path,
        default=None,
        help="optional GloVe file to validate load_glove on the demo vocab",
    )
    args = parser.parse_args(argv)

    samples = [
        "You are an idiot, and don't pretend otherwise!",
        "Visit http://example.com or __url__ now.",
        "",
    ]
    print("tokens:")
    for text in samples:
        print(f"  {text!r} -> {tokenize(text)}")

    vocab = build_vocab(samples, min_freq=1)
    print(f"vocab ({len(vocab)} tokens, first 8): {list(vocab)[:8]}")
    ids, mask = encode(samples, vocab, max_len=8)
    print(f"input_ids {ids.shape} {ids.dtype}:\n{ids}\nmask:\n{mask}")

    if args.glove is not None:
        matrix, stats = load_glove(args.glove, vocab, embed_dim=100)
        print(f"glove matrix {matrix.shape} {matrix.dtype}")
        print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    raise SystemExit(_demo())
