# PyTorch Transformer Attention & Positional Encoding Lab

A from-scratch **PyTorch** exploration of the core mathematical mechanisms behind Transformer architectures—implementing **Scaled Dot-Product Self-Attention**, **Sinusoidal Positional Encoding**, and **Multi-Head Transformer Encoders** without deprecated `torchtext` dependencies.

## Key Features
- **Parallel $Q, K, V$ Matrix Attention:** Demonstrates parallel query-key-value lookup with Levenshtein fuzzy token matching.
- **Custom Self-Attention Head (`SelfAttentionHead`):** Computes learned Query, Key, and Value linear projections and exports a token-to-token attention heatmap (`attention_weights_heatmap.png`).
- **Sinusoidal Positional Encoding:** Proves quantitatively how sine/cosine positional waves distinguish word order (e.g., *"he painted the car red"* vs. *"he painted the red car"*).
- **Multi-Head Transformer Encoder Benchmark:** Evaluates tensor dimensions and parameter counts across multi-layer `nn.TransformerEncoder` configurations.

## Setup & Usage
*Tested on Python 3.9.*

