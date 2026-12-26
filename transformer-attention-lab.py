import math
import re
from collections import Counter
from typing import List, Tuple
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Part 1: Parallel Matrix-Based Softmax Attention Lookup ---

FR_EN_DICT = {
    "le": "the",
    "chat": "cat",
    "est": "is",
    "sous": "under",
    "la": "the",
    "table": "table",
}


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes edit distance between two strings for fuzzy word matching."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def demo_matrix_attention_translation(sentence: str) -> str:
    """Demonstrates parallel Q, K, V scaled dot-product attention lookup."""
    vocab_in = sorted(set(FR_EN_DICT.keys()))
    vocab_out = sorted(set(FR_EN_DICT.values()))

    one_hot_in = {w: F.one_hot(torch.tensor(i), len(vocab_in)).float() for i, w in enumerate(vocab_in)}
    one_hot_out = {w: F.one_hot(torch.tensor(i), len(vocab_out)).float() for i, w in enumerate(vocab_out)}

    K = torch.stack([one_hot_in[k] for k in FR_EN_DICT.keys()])
    V = torch.stack([one_hot_out[v] for v in FR_EN_DICT.values()])
    d_k = K.shape[-1]

    matched_tokens = []
    for raw_tok in sentence.lower().split():
        closest = min(vocab_in, key=lambda k: levenshtein_distance(raw_tok, k))
        matched_tokens.append(closest)

    Q = torch.stack([one_hot_in[tok] for tok in matched_tokens])
    attn_weights = torch.softmax((Q @ K.T) / math.sqrt(d_k), dim=-1)
    out_vectors = attn_weights @ V

    translated_words = []
    for vec in out_vectors:
        best_idx = torch.argmax(vec).item()
        translated_words.append(vocab_out[best_idx])

    return " ".join(translated_words)


# --- Part 2: Sinusoidal Positional Encoding & Self-Attention Head ---

class Vocabulary:
    def __init__(self, sentences: List[str]):
        self.stoi = {"<unk>": 0}
        self.itos = ["<unk>"]
        counter = Counter()
        for s in sentences:
            counter.update(re.findall(r"[a-z]+", s.lower()))
        for word in counter:
            if word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)

    def encode(self, sentence: str) -> List[int]:
        tokens = re.findall(r"[a-z]+", sentence.lower())
        return [self.stoi.get(t, 0) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)


class SinusoidalPositionalEncoding(nn.Module):
    """Injects sine/cosine position waves so Transformers capture word order."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(0), :]


class SelfAttentionHead(nn.Module):
    """Custom Scaled Dot-Product Self-Attention Head built from scratch."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)
        pos_encoded = self.pos_encoder(embedded)

        q = self.query(pos_encoded)
        k = self.key(pos_encoded)
        v = self.value(pos_encoded)

        d_k = k.shape[-1]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
        weights = F.softmax(scores, dim=-1)
        context_out = weights @ v
        return context_out, weights, pos_encoded


def save_visualizations(tokens: List[str], attn_weights: torch.Tensor, pe_matrix: torch.Tensor):
    """Exports attention heatmap and sinusoidal positional encoding plots."""
    plt.figure(figsize=(6, 5))
    plt.imshow(attn_weights.detach().cpu().numpy(), cmap="viridis")
    plt.colorbar(label="Attention Weight")
    plt.xticks(range(len(tokens)), tokens, rotation=30)
    plt.yticks(range(len(tokens)), tokens)
    plt.title("Self-Attention Weights Heatmap (Q @ K^T / sqrt(d))")
    plt.tight_layout()
    plt.savefig("attention_weights_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    pe_np = pe_matrix[:30, :4].detach().cpu().numpy()
    for dim in range(pe_np.shape[1]):
        plt.plot(pe_np[:, dim], label=f"Dimension {dim}")
    plt.title("Sinusoidal Positional Encoding Waves Across Token Positions")
    plt.xlabel("Token Position Index")
    plt.ylabel("Encoding Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig("positional_encoding_waves.png", dpi=150)
    plt.close()
    print("Saved 'attention_weights_heatmap.png' and 'positional_encoding_waves.png'")


# --- Part 3: Multi-Head Attention & Transformer Encoder Verification ---

def run_pytorch_transformer_demo():
    configs = [
        ("Small Multi-Head Attention", 64, 4, 2),
        ("Lab Exercise Encoder", 240, 12, 12),
        ("Base Transformer Scale", 512, 8, 6),
    ]
    rows = []
    for name, d_model, nhead, num_layers in configs:
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=False)
        transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(device)
        dummy_src = torch.rand((20, 1, d_model)).to(device)
        encoded = transformer_encoder(dummy_src)
        params = sum(p.numel() for p in transformer_encoder.parameters())
        rows.append([name, f"d_model={d_model}, heads={nhead}, layers={num_layers}", str(tuple(encoded.shape)), f"{params:,}"])

    print("\n=== PYTORCH TRANSFORMER ENCODER ARCHITECTURE BENCHMARK ===")
    print(tabulate(rows, headers=["Configuration", "Hyperparameters", "Output Tensor Shape", "Parameters"], tablefmt="grid"))


def main():
    print(f"Running PyTorch Transformer Attention & Positional Encoding Lab on {device}...\n")

    sample_fr = "le chat est sous la tables"
    translated_en = demo_matrix_attention_translation(sample_fr)
    print("=== 1. PARALLEL Q-K-V ATTENTION LOOKUP (WITH FUZZY MATCHING) ===")
    print(f"Input French  : '{sample_fr}'")
    print(f"Output English: '{translated_en}'\n")

    corpus = [
        "he painted the car red",
        "he painted the red car",
        "transformers use self attention and positional encoding",
    ]
    vocab = Vocabulary(corpus)
    head = SelfAttentionHead(vocab_size=len(vocab), d_model=16).to(device)

    s1 = "he painted the car red"
    s2 = "he painted the red car"
    out1, weights1, _ = head(torch.tensor(vocab.encode(s1), dtype=torch.long).to(device))
    out2, _, _ = head(torch.tensor(vocab.encode(s2), dtype=torch.long).to(device))

    diff = torch.norm(out1 - out2).item()
    print("=== 2. POSITIONAL ENCODING & WORD-ORDER SENSITIVITY ===")
    print(f"Sentence A: '{s1}' -> Output Shape: {tuple(out1.shape)}")
    print(f"Sentence B: '{s2}' -> Output Shape: {tuple(out2.shape)}")
    print(f"L2 Representation Difference (due to word order): {diff:.4f}\n")

    save_visualizations(s1.split(), weights1, head.pos_encoder.pe)
    run_pytorch_transformer_demo()

    while True:
        user_text = input("\nEnter a short phrase from the vocabulary to inspect attention weights (or 'exit'): ").strip()
        if user_text.lower() == "exit":
            break
        encoded_ids = vocab.encode(user_text)
        if not encoded_ids:
            continue
        tokens = re.findall(r"[a-z]+", user_text.lower())
        _, weights, _ = head(torch.tensor(encoded_ids, dtype=torch.long).to(device))
        table_data = []
        for idx, tok in enumerate(tokens):
            row_scores = [f"{w:.2f}" for w in weights[idx].detach().cpu().tolist()]
            table_data.append([tok] + row_scores)
        print(tabulate(table_data, headers=["Query \\ Key"] + tokens, tablefmt="grid"))


if __name__ == "__main__":
    main()
