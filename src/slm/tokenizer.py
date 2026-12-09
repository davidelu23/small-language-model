import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        if targets is None:
            return logits, None
        else:
            b, c, v = logits.shape
            logits = logits.view(b * c, v)
            targets = targets.view(b * c)
            loss = F.cross_entropy(logits, targets)
            return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

def read():
    with open("data/input.txt", encoding="utf-8") as file:
        return file.read()

def encode(string) -> list[int]:
    return [stoi[c] for c in string]

def decode(code) -> str:
    if isinstance(code, torch.Tensor):
        code = code.tolist()
    return ''.join([itos[x] for x in code])

def get_batch(split):
    split_data = train_data if split == "train" else val_data
    length = len(split_data)
    start = torch.randint(length - context_size, (batch_size, ))
    xs = torch.stack([split_data[i:i+context_size] for i in start])
    ys = torch.stack([split_data[i+1:i+context_size+1] for i in start])
    return xs, ys

@torch.no_grad()
def estimate_loss(model):
    out = {}
    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_iters):
            xv, yv = get_batch(split)
            _ , loss = model(xv, yv)
            losses.append(loss.item())
        out[split] = np.mean(losses)
    return out["train"], out["val"]

if __name__ == "__main__":
    text = read()
    chars = sorted(set(text))
    vocab_size = len(chars)
    itos = {key : value for (key, value) in enumerate(chars)}
    stoi = {value : key for (key, value) in enumerate(chars)}
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    context_size = 10
    batch_size = 32
    max_new_tokens = 300
    eval_iters = 200
    x, y = get_batch("train")
    model = BigramModel(vocab_size)
    logits, loss = model(x, y)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = 5000
    print(loss)
    for i in range(steps):
        if i % 500 == 0:
            train_loss, val_loss = estimate_loss(model)
            print(f"step {i}: train {train_loss:.3f}, val {val_loss:.3f}")
        x, y = get_batch("train")
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(loss)

    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, max_new_tokens)
    for i in range(len(out)):
        print(decode(out[i]))