import pytest

from deepaffinity.features import add_special_tokens
from deepaffinity.tiny_tokenizer import tiny_tokenizer


@pytest.fixture(scope="session")
def tok():
    t = tiny_tokenizer()
    add_special_tokens(t)
    return t
