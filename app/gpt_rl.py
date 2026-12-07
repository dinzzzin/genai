import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 30
VOCAB_SIZE = 10_000
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512

GPT_WEIGHTS_PATH = "weights/gpt_rl.pth"
GPT_VOCAB_PATH = "weights/gpt_vocab.json"


def causal_attention_mask(n_dest: int, n_src: int, device: torch.device) -> torch.Tensor:
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len: int, vocab_size: int, embed_dim: int):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    def __init__(self, num_heads: int, embed_dim: int, ff_dim: int, dropout_rate: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        seq_len = x.size(1)
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        attn_output, attn_weights = self.attn(
            x, x, x,
            attn_mask=~allowed,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len: int = SEQ_LEN, vocab_size: int = VOCAB_SIZE,
                 embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS, ff_dim: int = FF_DIM):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x: torch.Tensor):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        logits = self.lm_head(x)
        return logits, attn_weights


# Load vocabulary and RL post-trained weights if available
vocab = {"<PAD>": 0, "<UNK>": 1}
inv_vocab = {0: "<PAD>", 1: "<UNK>"}

if os.path.exists(GPT_VOCAB_PATH):
    with open(GPT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    inv_vocab = {int(idx): word for word, idx in vocab.items()}

gpt_rl_model = GPT(SEQ_LEN, max(VOCAB_SIZE, len(vocab)), EMBED_DIM, NUM_HEADS, FF_DIM)
if os.path.exists(GPT_WEIGHTS_PATH):
    gpt_rl_model.load_state_dict(torch.load(GPT_WEIGHTS_PATH, map_location="cpu"))
gpt_rl_model.eval()


@torch.no_grad()
def generate_rl_text(prompt: str, max_new_tokens: int = 24, temperature: float = 0.7) -> str:
    """Generate text autoregressively from the RL post-trained GPT model."""
    gpt_rl_model.eval()
    words = prompt.lower().strip().split()
    if not words:
        words = ["the"]

    tokens = [vocab.get(w, vocab.get("<UNK>", 1)) for w in words]
    prompt_len = len(tokens)

    for _ in range(max_new_tokens):
        context = tokens[-SEQ_LEN:]
        x = torch.tensor([context], dtype=torch.long)
        logits, _ = gpt_rl_model(x)
        next_logits = logits[0, -1].clone()

        # Mask special tokens
        next_logits[vocab.get("<PAD>", 0)] = float("-inf")
        next_logits[vocab.get("<UNK>", 1)] = float("-inf")

        probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        tokens.append(next_id)

        # Stop early once the target closing phrase is completed
        generated_words = [inv_vocab.get(i, "<UNK>") for i in tokens[prompt_len:]]
        if len(generated_words) >= 8 and generated_words[-8:] == [
            "let", "me", "know", "if", "you", "have", "any", "other", "questions"
        ][-8:]:
            break

    generated_only = " ".join(inv_vocab.get(i, "<UNK>") for i in tokens[prompt_len:])
    return generated_only