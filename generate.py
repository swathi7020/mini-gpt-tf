print("🚨 generate.py is executing 🚨")

import tensorflow as tf
import numpy as np
from model.transformer import MiniGPT

# --------------------
# Load text & vocab FIRST
# --------------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

vocab = sorted(list(set(text)))
vocab_size = len(vocab)

char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}

# --------------------
# Model setup
# --------------------
SEQ_LENGTH = 40

model = MiniGPT(
    vocab_size=vocab_size,
    embed_dim=64,
    num_heads=4,
    num_layers=2,
    seq_length=SEQ_LENGTH
)

# 🔑 Build model by calling it once
dummy_input = tf.zeros((1, SEQ_LENGTH), dtype=tf.int32)
_ = model(dummy_input)

# Now load trained weights
model.load_weights("mini_gpt_weights.h5")


# --------------------
# Text generation function (NOW char2idx exists)
# --------------------
def generate_text(
    start_string,
    num_generate=200,
    temperature=1.0,
    strategy="temperature"
):
    input_indices = [char2idx[c] for c in start_string]
    input_indices = tf.expand_dims(input_indices, 0)

    generated_text = start_string

    for _ in range(num_generate):
        predictions = model(input_indices)
        predictions = predictions[:, -1, :]

        if strategy == "greedy":
            predicted_id = tf.argmax(predictions, axis=-1)[0].numpy()
        else:
            predictions = predictions / temperature
            predicted_id = tf.random.categorical(
                predictions, num_samples=1
            )[0, 0].numpy()

        generated_text += idx2char[predicted_id]

        input_indices = tf.concat(
            [input_indices, [[predicted_id]]], axis=1
        )
        input_indices = input_indices[:, -SEQ_LENGTH:]

    return generated_text

# --------------------
# Run generation
# --------------------
print("🚨 reached bottom of generate.py 🚨")

print("\n🧠 GREEDY DECODING:\n")
print(generate_text("Artificial intelligence", strategy="greedy"))

print("\n🧠 TEMPERATURE SAMPLING (0.8):\n")
print(generate_text("Artificial intelligence", temperature=0.8))
print("\n🚀 Text generation completed successfully")
