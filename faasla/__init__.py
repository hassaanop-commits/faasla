"""faasla: restore the spaces Urdu writers drop between words."""
from .model import Model, default_model, read_corpus, read_freq, train
from .segment import Change, Segmenter

__version__ = "0.1.0"


def fix(text: str, model: Model | None = None, **kwargs) -> str:
    """Return ``text`` with dropped inter-word spaces restored."""
    return Segmenter(model or default_model(), **kwargs).fix(text)


__all__ = ["Model", "Segmenter", "Change", "default_model", "fix", "read_corpus", "read_freq", "train"]
