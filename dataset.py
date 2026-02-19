import tensorflow as tf

# Load encoded data
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Build vocabulary
vocab = sorted(list(set(text)))
char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}

encoded = tf.constant([char2idx[c] for c in text], dtype=tf.int32)

# Hyperparameters
SEQ_LENGTH = 40
BATCH_SIZE = 8
BUFFER_SIZE = 1000

# Create sequences
sequences = tf.data.Dataset.from_tensor_slices(encoded)
sequences = sequences.batch(SEQ_LENGTH + 1, drop_remainder=True)

# Split input and target
def split_input_target(chunk):
    input_text = chunk[:-1]
    target_text = chunk[1:]
    return input_text, target_text

dataset = sequences.map(split_input_target)

# Shuffle and batch
dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

# Inspect one batch
for input_example, target_example in dataset.take(1):
    print("Input shape:", input_example.shape)
    print("Target shape:", target_example.shape)
    print("\nInput example:")
    print(input_example[0])
    print("\nTarget example:")
    print(target_example[0])
