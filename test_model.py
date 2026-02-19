import tensorflow as tf
from model.transformer import MiniGPT

# Hyperparameters
VOCAB_SIZE = 50
SEQ_LENGTH = 40
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2

# Dummy input
x = tf.random.uniform(
    (2, SEQ_LENGTH),
    minval=0,
    maxval=VOCAB_SIZE,
    dtype=tf.int32
)

model = MiniGPT(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    seq_length=SEQ_LENGTH
)

logits = model(x)

print("Input shape:", x.shape)
print("Output logits shape:", logits.shape)
