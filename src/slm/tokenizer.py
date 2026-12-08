import torch

def read():
    with open("data/input.txt", encoding="utf-8") as file:
        return file.read()

def encode(string) -> list[int]:
    return [stoi[c] for c in string]

def decode(code) -> str:
    return ''.join([itos[x] for x in code])

if __name__ == "__main__":
    text = read()
    chars = sorted(set(text))
    itos = {key : value for (key, value) in enumerate(chars)}
    stoi = {value : key for (key, value) in enumerate(chars)}
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, test_data = data[:n], data[n:]