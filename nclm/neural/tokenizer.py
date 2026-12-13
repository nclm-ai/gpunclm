"""Versioned UTF-8 byte tokenizer used by the Stage B text prototype."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


PAD_TOKEN_ID = 256
BOS_TOKEN_ID = 257
EOS_TOKEN_ID = 258
VOCAB_SIZE = 259
TOKENIZER_VERSION = "utf8_byte_v1"


@dataclass(frozen=True)
class ByteTokenizer:
    """Map UTF-8 bytes to IDs 0..255 and reserve three special token IDs."""

    version: str = TOKENIZER_VERSION
    pad_token_id: int = PAD_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    vocab_size: int = VOCAB_SIZE

    def __post_init__(self) -> None:
        if self.version != TOKENIZER_VERSION:
            raise ValueError(f"Unsupported tokenizer version: {self.version}")
        if (self.pad_token_id, self.bos_token_id, self.eos_token_id) != (256, 257, 258):
            raise ValueError("utf8_byte_v1 special token IDs are fixed")
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"utf8_byte_v1 vocabulary size must be {VOCAB_SIZE}")

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Encode text as UTF-8 byte IDs, optionally surrounding it with markers."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        token_ids = list(text.encode("utf-8"))
        if add_bos:
            token_ids.insert(0, self.bos_token_id)
        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "replace",
    ) -> str:
        """Decode byte IDs to Unicode text; invalid byte sequences use `errors`."""
        byte_values = bytearray()
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("token IDs must be integers")
            if 0 <= token_id <= 255:
                byte_values.append(token_id)
            elif token_id in {self.pad_token_id, self.bos_token_id, self.eos_token_id}:
                if not skip_special_tokens:
                    raise ValueError(
                        "Special tokens cannot be decoded as UTF-8 bytes; "
                        "use skip_special_tokens=True"
                    )
            else:
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
        return bytes(byte_values).decode("utf-8", errors=errors)


__all__ = [
    "ByteTokenizer",
    "PAD_TOKEN_ID",
    "BOS_TOKEN_ID",
    "EOS_TOKEN_ID",
    "VOCAB_SIZE",
    "TOKENIZER_VERSION",
]
