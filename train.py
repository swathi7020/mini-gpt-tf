import tensorflow as tf
from model.transformer import MiniGPT

# --------------------
# Load text
# --------------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

vocab = sorted(list(set(text)))
vocab_size = len(vocab)

char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}

encoded = tf.constant([char2idx[c] for c in text], dtype=tf.int32)

# --------------------
# Dataset preparation
# --------------------
SEQ_LENGTH = 40
BATCH_SIZE = 8
BUFFER_SIZE = 1000

dataset = tf.data.Dataset.from_tensor_slices(encoded)
dataset = dataset.batch(SEQ_LENGTH + 1, drop_remainder=True)

def split_input_target(chunk):
    return chunk[:-1], chunk[1:]

dataset = dataset.map(split_input_target)
dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

# --------------------
# Model
# --------------------
model = MiniGPT(
    vocab_size=vocab_size,
    embed_dim=64,
    num_heads=4,
    num_layers=2,
    seq_length=SEQ_LENGTH
)

# --------------------
# Loss & optimizer
# --------------------
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = tf.keras.optimizers.Adam(learning_rate=3e-4)

model.compile(optimizer=optimizer, loss=loss_fn)

# --------------------
# Train
# --------------------
EPOCHS = 10

model.fit(dataset, epochs=EPOCHS)

# --------------------
# Save model
# --------------------
model.save_weights("mini_gpt_weights.h5")
print("✅ Training complete. Model saved.")
