import tensorflow as tf
from tensorflow.keras import layers

# -------------------------------
# Causal Self-Attention
# -------------------------------
class CausalSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads
        )
        self.norm = layers.LayerNormalization()
        self.dropout = layers.Dropout(0.1)

    def call(self, x):
        seq_len = tf.shape(x)[1]

        # Causal mask (lower triangular)
        mask = tf.linalg.band_part(
            tf.ones((seq_len, seq_len)), -1, 0
        )

        attn_output = self.att(
            x, x,
            attention_mask=mask
        )

        x = x + self.dropout(attn_output)
        return self.norm(x)

# -------------------------------
# Feed Forward Network
# -------------------------------
class FeedForward(layers.Layer):
    def __init__(self, embed_dim):
        super().__init__()
        self.net = tf.keras.Sequential([
            layers.Dense(4 * embed_dim, activation="relu"),
            layers.Dense(embed_dim),
            layers.Dropout(0.1)
        ])
        self.norm = layers.LayerNormalization()

    def call(self, x):
        return self.norm(x + self.net(x))

# -------------------------------
# Transformer Block
# -------------------------------
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.att = CausalSelfAttention(embed_dim, num_heads)
        self.ffn = FeedForward(embed_dim)

    def call(self, x):
        x = self.att(x)
        return self.ffn(x)

# -------------------------------
# MiniGPT Model
# -------------------------------
class MiniGPT(tf.keras.Model):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, seq_length):
        super().__init__()

        self.token_emb = layers.Embedding(vocab_size, embed_dim)
        self.pos_emb = layers.Embedding(seq_length, embed_dim)

        self.blocks = [
            TransformerBlock(embed_dim, num_heads)
            for _ in range(num_layers)
        ]

        self.norm = layers.LayerNormalization()
        self.head = layers.Dense(vocab_size)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        positions = tf.range(0, seq_len)

        x = self.token_emb(x) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return self.head(x)
