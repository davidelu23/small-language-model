def read():
    with open("data/input.txt", encoding="utf-8") as file:
        return file.read()

if __name__ == "__main__":
    text = read()
    chars = sorted(set(text))
    print(''.join(chars))
