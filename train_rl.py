import os
import re
import json
import random
import copy
import urllib.request
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from app.gpt_rl import (
    GPT, SEQ_LEN, VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM,
    GPT_WEIGHTS_PATH, GPT_VOCAB_PATH
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")
os.makedirs("weights", exist_ok=True)

# Target format required for RL post-training
PREFIX_WORDS = ["that", "is", "a", "great", "question"]
SUFFIX_WORDS = ["let", "me", "know", "if", "you", "have", "any", "other", "questions"]
FORMAT_WORDS = PREFIX_WORDS + SUFFIX_WORDS


# =============================================================
# 1. Corpus & Vocabulary (from Practical_GPT.ipynb)
# =============================================================
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
CACHE_PATH = "monte_cristo.txt"

if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "r", encoding="utf-8") as fh:
        raw_text = fh.read()
else:
    print("Downloading The Count of Monte Cristo...")
    with urllib.request.urlopen(GUTENBERG_URL, timeout=60) as resp:
        raw_text = resp.read().decode("utf-8")
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        fh.write(raw_text)

start_idx = raw_text.find("Chapter 1")
end_idx = raw_text.rfind("Chapter 5")
text = raw_text[start_idx:end_idx]

clean_text = re.sub(r"[^a-zA-Z0-9\s]", "", text).lower()
tokens = clean_text.split()
counter = Counter(tokens)

top_words = [w for w, _ in counter.most_common(VOCAB_SIZE - 2)]
for fw in FORMAT_WORDS:
    if fw not in top_words:
        top_words[-1] = fw

vocab = {"<PAD>": 0, "<UNK>": 1}
for word in top_words:
    if word not in vocab:
        vocab[word] = len(vocab)

inv_vocab = {idx: word for word, idx in vocab.items()}
encoded = [vocab.get(w, 1) for w in tokens]


class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - SEQ_LEN

    def __getitem__(self, idx):
        return (
            torch.tensor(self.data[idx : idx + SEQ_LEN], dtype=torch.long),
            torch.tensor(self.data[idx + 1 : idx + SEQ_LEN + 1], dtype=torch.long),
        )


# =============================================================
# 2. Pretrain Base GPT on Next-Token Prediction
# =============================================================
def pretrain_gpt(model: nn.Module, steps: int = 400):
    print(f"\n--- Step 1: Pretraining GPT ({steps} steps) ---")
    dataset = TextDataset(encoded)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    model.train()
    step = 0
    while step < steps:
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 100 == 0:
                print(f"Pretrain Step [{step}/{steps}] - Loss: {loss.item():.4f}")
            if step >= steps:
                break


# =============================================================
# 3. Warm-Start Policy on Format Structure (Before RL)
# =============================================================
def warm_start_format(model: nn.Module, steps: int = 120):
    """Brief SFT warm-start so the policy samples valid format trajectories during RL."""
    print(f"\n--- Step 2: Format Warm-Start ({steps} steps) ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    prompts = [
        ["what", "is", "the", "secret"],
        ["tell", "me", "about", "the", "count"],
        ["who", "is", "monte", "cristo"],
        ["explain", "the", "plan"],
        ["where", "is", "the", "treasure"],
        ["why", "did", "he", "return"],
    ]

    model.train()
    for step in range(1, steps + 1):
        batch_x, batch_y = [], []
        for _ in range(32):
            p = random.choice(prompts)
            # Pick a random 6-word snippet from Monte Cristo as the middle answer
            r_idx = random.randint(0, len(tokens) - 10)
            middle = [w if w in vocab else "the" for w in tokens[r_idx : r_idx + 6]]
            full_seq = (p + PREFIX_WORDS + middle + SUFFIX_WORDS)[: SEQ_LEN + 1]
            ids = [vocab.get(w, 1) for w in full_seq]
            # Pad to SEQ_LEN + 1
            ids = ids + [0] * (SEQ_LEN + 1 - len(ids))
            batch_x.append(ids[:-1])
            batch_y.append(ids[1:])

        x_tensor = torch.tensor(batch_x, dtype=torch.long, device=device)
        y_tensor = torch.tensor(batch_y, dtype=torch.long, device=device)

        optimizer.zero_grad()
        logits, _ = model(x_tensor)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y_tensor.reshape(-1))
        loss.backward()
        optimizer.step()

        if step % 40 == 0:
            print(f"Warm-start Step [{step}/{steps}] - Loss: {loss.item():.4f}")


# =============================================================
# 4. Shaped Reward & REINFORCE Post-Training (from Module 10)
# =============================================================
def shaped_format_reward(generated_words: list[str]) -> float:
    """
    Rewards sequences that:
    1. Start with: 'that is a great question'
    2. End with:   'let me know if you have any other questions'
    3. Avoid repeating the same word consecutively (prevents mode collapse)
    """
    reward = 0.0

    # 1. Exact prefix check
    for i, target_w in enumerate(PREFIX_WORDS):
        if i < len(generated_words) and generated_words[i] == target_w:
            reward += 3.0
    if generated_words[: len(PREFIX_WORDS)] == PREFIX_WORDS:
        reward += 30.0
    else:
        reward -= 15.0

    # 2. Exact suffix check
    for offset, target_w in enumerate(reversed(SUFFIX_WORDS)):
        idx = len(generated_words) - 1 - offset
        if idx >= len(PREFIX_WORDS) and generated_words[idx] == target_w:
            reward += 3.0
    if generated_words[-len(SUFFIX_WORDS) :] == SUFFIX_WORDS:
        reward += 30.0
    else:
        reward -= 15.0

    # 3. Anti-repetition penalty (prevents 'me me me' collapse)
    repeats = sum(
        1 for i in range(1, len(generated_words))
        if generated_words[i] == generated_words[i - 1]
    )
    reward -= 10.0 * repeats

    return reward


class GPTPolicy:
    def __init__(self, model: nn.Module, ref_model: nn.Module, optimizer: torch.optim.Optimizer):
        self.model = model
        self.ref_model = ref_model
        self.optimizer = optimizer

    def sample_action(self, token_ids: list[int]):
        """Sample next token and return differentiable log_prob + KL penalty vs base model."""
        context = token_ids[-SEQ_LEN:]
        x = torch.tensor([context], dtype=torch.long, device=device)

        logits, _ = self.model(x)
        next_logits = logits[0, -1].clone()
        next_logits[0] = float("-inf")
        next_logits[1] = float("-inf")
        probs = F.softmax(next_logits, dim=-1)

        with torch.no_grad():
            ref_logits, _ = self.ref_model(x)
            ref_next = ref_logits[0, -1].clone()
            ref_next[0] = float("-inf")
            ref_next[1] = float("-inf")
            ref_log_probs = F.log_softmax(ref_next, dim=-1)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        kl = log_prob - ref_log_probs[action]
        return action.item(), log_prob, kl

    def compute_loss(self, batch_logp: list[torch.Tensor], weights: list[float], batch_kl: list[torch.Tensor]) -> torch.Tensor:
        logp_tensor = torch.stack(batch_logp).to(device)
        kl_tensor = torch.stack(batch_kl).to(device)
        w_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device).detach()
        if len(w_tensor) > 1:
            w_tensor = (w_tensor - w_tensor.mean()) / (w_tensor.std(unbiased=False) + 1e-8)
        # Policy gradient loss + small KL regularization to preserve English fluency
        return -(logp_tensor * w_tensor).mean() + 0.05 * kl_tensor.mean()


def post_train_rl(model: nn.Module, ref_model: nn.Module, epochs: int = 120, episodes_per_epoch: int = 16):
    print(f"\n--- Step 3: RL Post-Training with REINFORCE ({epochs} epochs) ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    policy = GPTPolicy(model, ref_model, optimizer)

    prompts = [
        "what is the secret",
        "tell me about the count",
        "who is monte cristo",
        "explain the plan",
        "where is the treasure",
        "why did he return",
    ]

    # 5 prefix words + 6 content words + 9 suffix words = 20 tokens
    gen_len = len(PREFIX_WORDS) + 6 + len(SUFFIX_WORDS)

    model.train()
    for epoch in range(1, epochs + 1):
        batch_logp = []
        batch_kl = []
        batch_weights = []
        ep_rewards = []
        format_hits = 0

        for _ in range(episodes_per_epoch):
            prompt = random.choice(prompts)
            token_ids = [vocab.get(w, 1) for w in prompt.split()]
            prompt_len = len(token_ids)
            ep_logps, ep_kls = [], []

            for _ in range(gen_len):
                act, logp, kl = policy.sample_action(token_ids)
                token_ids.append(act)
                ep_logps.append(logp)
                ep_kls.append(kl)

            gen_words = [inv_vocab[i] for i in token_ids[prompt_len:]]
            rew = shaped_format_reward(gen_words)
            ep_rewards.append(rew)

            if (
                gen_words[: len(PREFIX_WORDS)] == PREFIX_WORDS
                and gen_words[-len(SUFFIX_WORDS) :] == SUFFIX_WORDS
            ):
                format_hits += 1

            batch_logp.extend(ep_logps)
            batch_kl.extend(ep_kls)
            batch_weights.extend([rew] * len(ep_logps))

        optimizer.zero_grad()
        loss = policy.compute_loss(batch_logp, batch_weights, batch_kl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"RL Epoch [{epoch:3d}/{epochs}] | Loss: {loss.item():+.4f} | "
                f"Mean Reward: {np.mean(ep_rewards):+6.2f} | "
                f"Exact Format Rate: {format_hits / episodes_per_epoch:5.1%}"
            )


if __name__ == "__main__":
    gpt_model = GPT(SEQ_LEN, len(vocab), EMBED_DIM, NUM_HEADS, FF_DIM).to(device)

    # 1. Pretrain base GPT on Monte Cristo
    pretrain_gpt(gpt_model, steps=400)
    ref_model = copy.deepcopy(gpt_model).eval()

    # 2. Warm-start format structure
    warm_start_format(gpt_model, steps=120)

    # 3. Post-train with REINFORCE + KL penalty
    post_train_rl(gpt_model, ref_model, epochs=120, episodes_per_epoch=16)

    # 4. Save trained weights and vocabulary
    torch.save(gpt_model.state_dict(), GPT_WEIGHTS_PATH)
    with open(GPT_VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f)

    print(f"\nSaved RL post-trained model to {GPT_WEIGHTS_PATH} and {GPT_VOCAB_PATH}")