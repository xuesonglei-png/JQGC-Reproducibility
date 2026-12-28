"""Graph compression, with training dependencies loaded only for research workflows."""

__all__ = ["Config", "Dataset", "SearchResult", "compress", "load_compressed", "load_dataset"]


def __getattr__(name):
    if name in {"Config", "SearchResult", "compress"}:
        from . import pipeline
        return getattr(pipeline, name)
    if name in {"Dataset", "load_compressed", "load_dataset"}:
        from . import data
        return getattr(data, name)
    raise AttributeError(name)
