"""Token datasets for tiny-transformer experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset


class TokenChunkDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):  # type: ignore[misc]
    """Fixed-length causal-LM chunks with next-token targets.

    Input token ids should already include document-boundary/EOS handling performed by
    the caller. Non-overlapping chunks are the default to reduce memorization of repeated
    overlapping context in tiny experiments.
    """

    def __init__(self, token_ids: Sequence[int], sequence_length: int, *, stride: int | None = None) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        self.token_ids = torch.tensor(list(token_ids), dtype=torch.long)
        self.sequence_length = sequence_length
        self.stride = stride or sequence_length
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        self._starts = list(range(0, max(len(self.token_ids) - sequence_length, 0), self.stride))

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self._starts[index]
        end = start + self.sequence_length + 1
        window = self.token_ids[start:end]
        return window[:-1], window[1:]


def concatenate_token_streams(
    streams: Sequence[Sequence[int]], *, separator_token_id: int | None = None
) -> list[int]:
    output: list[int] = []
    for index, stream in enumerate(streams):
        output.extend(stream)
        if separator_token_id is not None and index != len(streams) - 1:
            output.append(separator_token_id)
    return output
