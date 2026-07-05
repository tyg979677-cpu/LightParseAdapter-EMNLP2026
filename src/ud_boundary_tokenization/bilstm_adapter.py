from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ud_boundary_tokenization.experiment import PUNCTUATION, make_tokens, tokens_to_boundary_set


PAD = "<pad>"
UNK = "<unk>"
RANDOM_SEED = 20260520


@dataclass
class BoundaryExample:
    sentence: str
    labels: list[int]


class BoundaryDataset(Dataset):
    def __init__(self, examples: list[BoundaryExample], char_to_id: dict[str, int]):
        self.examples = examples
        self.char_to_id = char_to_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        example = self.examples[index]
        char_ids = [self.char_to_id.get(ch, self.char_to_id[UNK]) for ch in example.sentence]
        return torch.tensor(char_ids, dtype=torch.long), torch.tensor(example.labels, dtype=torch.float32), example.sentence


class BiLSTMBoundaryModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 64, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, char_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(char_ids))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=char_ids.size(1))
        return self.classifier(self.dropout(unpacked)).squeeze(-1)


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def boundary_examples(items: Iterable[dict]) -> list[BoundaryExample]:
    examples = []
    for item in items:
        sentence = item["sentence"]
        if len(sentence) <= 1:
            continue
        gold_boundaries = tokens_to_boundary_set(item["gold_tokens"])
        labels = [1 if boundary in gold_boundaries else 0 for boundary in range(1, len(sentence))]
        examples.append(BoundaryExample(sentence=sentence, labels=labels))
    return examples


def build_vocab(examples: Iterable[BoundaryExample], min_count: int = 1) -> dict[str, int]:
    counts: dict[str, int] = {}
    for example in examples:
        for char in example.sentence:
            counts[char] = counts.get(char, 0) + 1
    vocab = {PAD: 0, UNK: 1}
    for char, count in sorted(counts.items()):
        if count >= min_count:
            vocab[char] = len(vocab)
    return vocab


def collate_batch(batch: list[tuple[torch.Tensor, torch.Tensor, str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    char_ids, labels, sentences = zip(*batch)
    lengths = torch.tensor([len(x) for x in char_ids], dtype=torch.long)
    max_len = int(lengths.max())
    padded_chars = torch.zeros(len(batch), max_len, dtype=torch.long)
    padded_labels = torch.full((len(batch), max_len), -100.0, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for idx, (chars, labs) in enumerate(zip(char_ids, labels)):
        padded_chars[idx, : len(chars)] = chars
        if len(labs):
            padded_labels[idx, : len(labs)] = labs
            mask[idx, : len(labs)] = True
    return padded_chars, padded_labels, mask, lengths, list(sentences)


def train_bilstm_boundary_model(
    train_items: list[dict],
    dev_items: list[dict],
    *,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.002,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
    seed: int = RANDOM_SEED,
) -> tuple[BiLSTMBoundaryModel, dict[str, int], float, list[dict[str, float]]]:
    set_seed(seed)
    train_examples = boundary_examples(train_items)
    dev_examples = boundary_examples(dev_items)
    vocab = build_vocab(train_examples + dev_examples)
    model = BiLSTMBoundaryModel(len(vocab), embedding_dim=embedding_dim, hidden_dim=hidden_dim)

    positives = sum(sum(example.labels) for example in train_examples)
    negatives = sum(len(example.labels) - sum(example.labels) for example in train_examples)
    pos_weight = torch.tensor([negatives / max(1, positives)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    loader = DataLoader(
        BoundaryDataset(train_examples, vocab),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for chars, labels, mask, lengths, _sentences in loader:
            optimizer.zero_grad()
            logits = model(chars, lengths)
            loss = criterion(logits, labels)
            loss = loss[mask].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        threshold, dev_f1 = tune_threshold(model, vocab, dev_items)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_boundary_f1": dev_f1, "threshold": threshold})
        print(
            f"epoch={epoch} train_loss={history[-1]['train_loss']:.4f} dev_boundary_f1={dev_f1:.4f} threshold={threshold:.3f}",
            flush=True,
        )
    threshold, _ = tune_threshold(model, vocab, dev_items)
    return model, vocab, threshold, history


def predict_boundary_probabilities(model: BiLSTMBoundaryModel, char_to_id: dict[str, int], sentence: str) -> np.ndarray:
    if len(sentence) <= 1:
        return np.asarray([], dtype=float)
    model.eval()
    ids = torch.tensor([[char_to_id.get(ch, char_to_id[UNK]) for ch in sentence]], dtype=torch.long)
    lengths = torch.tensor([len(sentence)], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids, lengths)[0, : len(sentence) - 1]
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs


def predict_tokens(model: BiLSTMBoundaryModel, char_to_id: dict[str, int], threshold: float, sentence: str) -> list[str]:
    if len(sentence) <= 1:
        return [sentence] if sentence else []
    probs = predict_boundary_probabilities(model, char_to_id, sentence)
    boundaries = {idx + 1 for idx, prob in enumerate(probs) if prob >= threshold}
    for idx in range(1, len(sentence)):
        if sentence[idx - 1] in PUNCTUATION or sentence[idx] in PUNCTUATION:
            boundaries.add(idx)
    return make_tokens(sentence, boundaries)


def boundary_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    pred = tokens_to_boundary_set(pred_tokens)
    gold = tokens_to_boundary_set(gold_tokens)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    precision = tp / len(pred)
    recall = tp / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def tune_threshold(model: BiLSTMBoundaryModel, char_to_id: dict[str, int], dev_items: list[dict]) -> tuple[float, float]:
    candidates = np.linspace(0.25, 0.75, 21)
    scored = []
    for threshold in candidates:
        scores = [
            boundary_f1(predict_tokens(model, char_to_id, float(threshold), item["sentence"]), item["gold_tokens"])
            for item in dev_items
        ]
        scored.append((float(threshold), float(np.mean(scores))))
    scored.sort(key=lambda row: (row[1], row[0]), reverse=True)
    return scored[0]
