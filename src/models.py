"""Neural architectures for the multi-label Jigsaw toxicity task.

Design note (the "same head, different encoder" idea from the proposal)
----------------------------------------------------------------------
Both models answer exactly the same question -- "given a comment, output one
raw logit per toxicity label" -- and therefore share the same classification
head shape: ``dropout -> Linear(hidden, num_labels)``.  Only the *encoder*
differs:

* :class:`BiLSTMTox` learns token embeddings from scratch (or loads GloVe) and
  encodes the sequence with a single bidirectional LSTM.  Because an LSTM has
  no ``[CLS]`` token, the sequence is summarised by concatenating masked
  max-pooling and masked mean-pooling over the real (non-padding) tokens.
* :class:`BertTox` reuses a pretrained Hugging Face transformer and summarises
  the sequence with its ``[CLS]``/pooler representation (DistilBERT has no
  pooler, so the first token's contextual state is used).

Keeping the loss (``BCEWithLogitsLoss``) and the output layer identical means
any test-set difference between the two systems can be attributed to the
encoder rather than to a different decision rule.  Both modules return *raw
logits* of shape ``[batch, num_labels]``; apply ``sigmoid`` only at inference
time and use ``BCEWithLogitsLoss`` during training for numerical stability.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from transformers import AutoConfig, AutoModel

__all__ = ["BiLSTMTox", "BertTox"]


# ---------------------------------------------------------------------------
# BiLSTM encoder
# ---------------------------------------------------------------------------
class BiLSTMTox(nn.Module):
    """BiLSTM sentence encoder with a masked max+mean pooling head.

    Parameters
    ----------
    vocab_size:
        Size of the token vocabulary (row ``0`` is reserved for padding).
    embed_dim:
        Embedding dimension (100 matches the usual 100-d GloVe vectors).
    hidden:
        Even width of the BiLSTM representation (bidirectional output).  The
        layer allocates ``hidden // 2`` units per direction, so the
        concatenated max+mean pooling is ``2 * hidden`` wide, exactly the
        input width of the ``Linear(hidden * 2, num_labels)`` head from the
        design.
    dropout:
        Dropout probability applied to the pooled representation.
    num_labels:
        Number of toxicity labels (6 for Jigsaw).
    pretrained_emb:
        Optional ``[vocab_size, embed_dim]`` tensor/array of pretrained
        embeddings (e.g. GloVe).  The values are copied into the embedding
        matrix.  The argument is deliberately *not* downloaded here.
    freeze_emb:
        If ``True`` the embedding matrix does not receive gradients (useful
        for a GloVe baseline / probing experiment).

    Inputs: ``input_ids`` ``[B, L]`` and ``attention_mask`` ``[B, L]``.
    Output: raw logits ``[B, num_labels]``.

    Padding is excluded from both pooling operations.  A row whose mask is
    entirely zero (a fully padded / empty comment) produces a zero pooled
    vector instead of ``-inf``/``NaN`` so the batch stays finite.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden: int = 128,
        dropout: float = 0.3,
        num_labels: int = 6,
        pretrained_emb: Optional[Any] = None,
        freeze_emb: bool = False,
    ) -> None:
        super().__init__()
        vocab_size = int(vocab_size)
        embed_dim = int(embed_dim)
        hidden = int(hidden)
        num_labels = int(num_labels)
        if vocab_size <= 0 or embed_dim <= 0 or hidden < 2 or hidden % 2 != 0:
            raise ValueError(
                "vocab_size and embed_dim must be positive, and hidden must be "
                "an even integer >= 2"
            )

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden = hidden
        self.num_labels = num_labels

        # padding_idx=0: the padding embedding stays zero and is not updated.
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        if pretrained_emb is not None:
            if isinstance(pretrained_emb, torch.Tensor):
                emb = pretrained_emb.detach().to(
                    device=self.embedding.weight.device, dtype=torch.float32
                )
            else:
                # torch.tensor makes a writable copy (numpy views may be
                # read-only, which torch.as_tensor would warn about).
                emb = torch.tensor(pretrained_emb, dtype=torch.float32)
            if emb.dim() != 2 or tuple(emb.shape) != (vocab_size, embed_dim):
                raise ValueError(
                    "pretrained_emb must have shape "
                    f"({vocab_size}, {embed_dim}), got {tuple(emb.shape)}"
                )
            with torch.no_grad():
                # copy_ keeps the module's parameter object (and its device).
                self.embedding.weight.copy_(emb)

        if freeze_emb:
            self.embedding.weight.requires_grad_(False)

        # ``hidden`` is the *bidirectional* output width; each direction gets
        # hidden // 2 units.  Max+mean pooling then yields exactly 2 * hidden
        # features for the shared linear head.
        self.lstm_hidden = hidden // 2
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=self.lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pooled_dim = hidden * 2
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, num_labels)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        input_ids = input_ids.long()
        mask = attention_mask.bool()
        if mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask {tuple(mask.shape)} must match input_ids "
                f"{tuple(input_ids.shape)}"
            )

        emb = self.embedding(input_ids)
        encoded, _ = self.lstm(emb)  # [B, L, 2 * lstm_hidden]

        valid = mask.unsqueeze(-1)  # [B, L, 1]
        lengths = mask.sum(dim=1, keepdim=True).to(encoded.dtype)  # [B, 1]
        has_tokens = lengths > 0

        # Masked max-pool.  -1e4 (not -inf) keeps fully padded rows finite.
        masked = encoded.masked_fill(~valid, -1e4)
        max_pooled = masked.max(dim=1).values

        # Masked mean-pool; clamp avoids division by zero on empty rows.
        mean_pooled = (encoded * valid.to(encoded.dtype)).sum(dim=1) / lengths.clamp(
            min=1.0
        )

        zero = torch.zeros_like(max_pooled)
        max_pooled = torch.where(has_tokens, max_pooled, zero)
        mean_pooled = torch.where(has_tokens, mean_pooled, zero)

        pooled = torch.cat([max_pooled, mean_pooled], dim=-1)  # [B, 2*hidden]
        return self.classifier(self.dropout(pooled))


# ---------------------------------------------------------------------------
# Transformer encoder
# ---------------------------------------------------------------------------

# Tiny, randomly-initialised configurations used when ``pretrained=False``.
# They keep unit/shape tests fast and offline (a DistilBERT checkpoint is
# ~260 MB).  ``AutoConfig.for_model`` accepts the model-type string, so no
# architecture-specific config class has to be imported here.
_TINY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "distilbert": dict(
        vocab_size=1000,
        max_position_embeddings=128,
        dim=64,
        hidden_dim=128,
        n_layers=2,
        n_heads=2,
    ),
    "bert": dict(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=128,
    ),
}


def _guess_model_type(model_name: str) -> str:
    """Infer a Hugging Face model type from a checkpoint name (offline)."""
    name = str(model_name).lower()
    # Order matters ("xlm-roberta" before "roberta").
    for model_type in (
        "distilbert",
        "xlm-roberta",
        "roberta",
        "deberta-v2",
        "deberta",
        "albert",
        "electra",
        "longformer",
        "bert",
    ):
        if model_type in name:
            return model_type
    return "bert"


def _tiny_config(model_type: str, num_labels: int) -> Any:
    """Build a small random config for ``model_type`` without downloading."""
    overrides = _TINY_CONFIGS.get(model_type)
    if overrides is None:
        # Reuse the BERT-shaped tiny config for other BERT-family encoders;
        # only parameter shapes matter when the weights are random.
        overrides = _TINY_CONFIGS["bert"]
        try:
            config = AutoConfig.for_model(model_type, **overrides)
        except Exception:  # unknown/unsupported model type
            config = AutoConfig.for_model("bert", **overrides)
    else:
        config = AutoConfig.for_model(model_type, **overrides)
    config.num_labels = int(num_labels)
    return config


class BertTox(nn.Module):
    """Transformer encoder + the same dropout/linear toxicity head.

    Parameters
    ----------
    model_name:
        Hugging Face checkpoint name, e.g. ``"distilbert-base-uncased"``.
    dropout:
        Dropout probability before the classification layer.
    num_labels:
        Number of toxicity labels (6 for Jigsaw).
    pretrained:
        * ``True`` (default): download/load ``model_name`` via
          ``AutoConfig.from_pretrained`` + ``AutoModel.from_pretrained``.
        * ``False``: build a *tiny* randomly-initialised encoder from a local
          config only.  Useful for unit tests and CPU smoke tests; no network
          access and no large download.

    Inputs: ``input_ids`` ``[B, L]`` and ``attention_mask`` ``[B, L]``.
    Output: raw logits ``[B, num_labels]`` (sigmoid is applied by the caller).

    ``[CLS]``/pooler output is used when the encoder provides
    ``pooler_output`` (BERT, RoBERTa); otherwise the first token's final
    hidden state is used (DistilBERT).  This is the "shared head" of the
    proposal: identical loss and output layer, different encoder.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        dropout: float = 0.3,
        num_labels: int = 6,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_labels = int(num_labels)
        self.pretrained = bool(pretrained)

        if self.pretrained:
            # transformers 5.x: pass the loaded config explicitly, which keeps
            # the architecture and the weights in sync.
            self.config = AutoConfig.from_pretrained(model_name)
            self.config.num_labels = self.num_labels
            self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        else:
            self.config = _tiny_config(_guess_model_type(model_name), self.num_labels)
            self.encoder = AutoModel.from_config(self.config)

        hidden_size = getattr(self.config, "hidden_size", None)
        if hidden_size is None:  # DistilBERT exposes ``dim``
            hidden_size = getattr(self.config, "dim", None)
        if hidden_size is None:  # last resort, e.g. encoder-decoder configs
            hidden_size = getattr(self.config, "d_model", None)
        if hidden_size is None:
            raise AttributeError(
                f"Could not infer hidden size for {model_name!r} from its config"
            )
        self.hidden_size = int(hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, self.num_labels)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            if isinstance(outputs, tuple):
                hidden = outputs[0]
            else:
                hidden = outputs.last_hidden_state
            pooled = hidden[:, 0]  # [CLS] / first token

        return self.classifier(self.dropout(pooled))
