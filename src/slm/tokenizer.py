import torch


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
    split_data = train_data if split == "train" else test_data
    length = len(split_data)
    start = torch.randint(length - context_size, (batch_size, ))
    xs = torch.stack([split_data[i:i+context_size] for i in start])
    ys = torch.stack([split_data[i+1:i+context_size+1] for i in start])
    return xs, ys

if __name__ == "__main__":
    text = read()
    chars = sorted(set(text))
    itos = {key : value for (key, value) in enumerate(chars)}
    stoi = {value : key for (key, value) in enumerate(chars)}
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, test_data = data[:n], data[n:]

    context_size = 8
    batch_size = 10
    get_batch("train")