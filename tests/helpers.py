from omegaconf import OmegaConf

from deepaffinity.features import Event

TINY_MODEL = OmegaConf.create(
    {
        "backbone": "tiny-random",
        "tokenizer": "tiny",
        "max_length": 128,
        "category_dim": 8,
        "structured": True,
        "random_init": {
            "model_type": "llama",
            "vocab_size": 600,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
        },
    }
)


def purchase(ts, cat="Clothing > Women > Dresses", text="acme dress", **aspects):
    return Event(ts, "purchase", text, cat, aspects)
