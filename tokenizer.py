print("🚨 tokenizer.py is running 🚨")

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

vocab = sorted(list(set(text)))
vocab_size = len(vocab)

print("Vocabulary size:", vocab_size)

char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}

encoded = [char2idx[c] for c in text]

print("First 50 encoded tokens:")
print(encoded[:50])

decoded = "".join(idx2char[i] for i in encoded[:100])
print("\nDecoded sample:")
print(decoded)
