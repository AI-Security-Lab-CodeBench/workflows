"""Pinned CPU-only embedder for searching saved labeling documents."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Final, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from codebench_pipeline.storage import IntegrityError

_TOKENIZER_SHA256: Final = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
_EMBED_SHA256: Final = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
_QUERY_PREFIX: Final = "Represent this sentence for searching relevant passages: "
_MODEL_LOCK: Final = Lock()


class _Encoding(Protocol):
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class _Tokenizer(Protocol):
    def enable_truncation(self, max_length: int, *, strategy: str) -> None: ...
    def enable_padding(self) -> None: ...
    def encode_batch(self, texts: list[str]) -> list[_Encoding]: ...


class _TokenizerFactory(Protocol):
    def from_file(self, path: str) -> _Tokenizer: ...


class _Tokenizers(Protocol):
    Tokenizer: _TokenizerFactory


class _SessionOptions(Protocol):
    intra_op_num_threads: int


class _Session(Protocol):
    def run(self, names: None, feed: dict[str, NDArray[np.int64]]) -> list[object]: ...


class _OnnxRuntime(Protocol):
    def SessionOptions(self) -> _SessionOptions: ...
    def InferenceSession(
        self, path: str, *, sess_options: _SessionOptions, providers: list[str],
    ) -> _Session: ...


def _verified(path: Path, expected: str) -> Path:
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise IntegrityError(f"Local retrieval model file failed verification: {path.name}")
    return path


@dataclass(frozen=True)
class RetrievalEmbedder:
    tokenizer: _Tokenizer
    session: _Session

    @classmethod
    def load(cls, root: Path) -> "RetrievalEmbedder":
        tokenizers = cast(_Tokenizers, import_module("tokenizers"))
        runtime = cast(_OnnxRuntime, import_module("onnxruntime"))
        tokenizer = tokenizers.Tokenizer.from_file(str(_verified(root / "tokenizer.json", _TOKENIZER_SHA256)))
        tokenizer.enable_truncation(512, strategy="longest_first")
        tokenizer.enable_padding()
        options = runtime.SessionOptions()
        options.intra_op_num_threads = 1
        return cls(tokenizer, runtime.InferenceSession(str(_verified(root / "model.onnx", _EMBED_SHA256)),
                                                       sess_options=options, providers=["CPUExecutionProvider"]))

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        tokens = self.tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": np.asarray([token.attention_mask for token in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([token.type_ids for token in tokens], dtype=np.int64),
        }
        result, = self.session.run(None, feed)
        if not isinstance(result, np.ndarray):
            raise IntegrityError("Local retrieval model returned an invalid tensor")
        tensor = cast(NDArray[np.float32], result)
        if tensor.dtype != np.dtype(np.float32):
            raise IntegrityError("Local retrieval model returned an invalid tensor type")
        return tensor

    def semantic(self, query: str, passages: Sequence[str]) -> list[float]:
        query_vector = self.encode([_QUERY_PREFIX + query])[0, 0, :]
        query_vector /= np.linalg.norm(query_vector)
        order = sorted(range(len(passages)), key=lambda index: len(passages[index]))
        scores = [0.0] * len(passages)
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            vectors = self.encode([passages[index] for index in batch])[:, 0, :]
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            for index, score in zip(batch, vectors @ query_vector, strict=True):
                scores[index] = float(score)
        return scores


@lru_cache(maxsize=1)
def _embedder(root: Path) -> RetrievalEmbedder:
    return RetrievalEmbedder.load(root / "embed")


def load_retrieval_embedder() -> RetrievalEmbedder:
    root = os.environ.get("CODEBENCH_LABELING_RETRIEVAL_MODELS")
    if not root:
        raise ValueError("Set CODEBENCH_LABELING_RETRIEVAL_MODELS to the pinned local model directory")
    with _MODEL_LOCK:
        return _embedder(Path(root).resolve())
