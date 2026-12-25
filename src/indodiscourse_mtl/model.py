"""IndoBERTweet STL and hard-parameter-sharing MTL classifier."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class TaskClassificationHead(nn.Module):
    """Independent per-task head: Dropout(0.1) -> Linear(hidden_size, num_labels)."""

    def __init__(self, hidden_size: int, num_labels: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, cls_hidden: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(cls_hidden))


class IndoBERTweetClassifier(nn.Module):
    """Shared encoder (no pooler_output, no token_type_ids) with independent heads.

    Matches Chapter III Eq. (5)–(6) and Eq. (10):
    - Raw ``last_hidden_state[:, 0, :]`` ``[CLS]`` vector.
    - Separate ``Dropout(0.1)`` + ``Linear(H, 2)`` per active task.
    """

    def __init__(
        self,
        encoder: nn.Module,
        tasks: Sequence[str],
        dropout: float = 0.1,
        num_labels: int = 2,
    ) -> None:
        super().__init__()
        if not tasks:
            raise ValueError("tasks must be non-empty")
        if getattr(encoder, "pooler", None) is not None:
            raise ValueError("Encoder must be instantiated with add_pooling_layer=False")
        self.encoder = encoder
        self.tasks = tuple(tasks)
        hidden_size = int(encoder.config.hidden_size)
        self.heads = nn.ModuleDict(
            {
                task: TaskClassificationHead(
                    hidden_size=hidden_size, num_labels=num_labels, dropout=dropout
                )
                for task in self.tasks
            }
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str,
        tasks: Sequence[str],
        dropout: float = 0.1,
        num_labels: int = 2,
    ) -> IndoBERTweetClassifier:
        """Load the pinned Hugging Face backbone with ``add_pooling_layer=False``."""
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(
            repo_id,
            revision=revision,
            add_pooling_layer=False,
        )
        if getattr(encoder, "pooler", None) is not None:
            encoder.pooler = None
        return cls(encoder=encoder, tasks=tasks, dropout=dropout, num_labels=num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden = outputs.last_hidden_state[:, 0, :]
        return {task: self.heads[task](cls_hidden) for task in self.tasks}
