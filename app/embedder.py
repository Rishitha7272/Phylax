from functools import lru_cache

from fastembed import TextEmbedding

from app import config


@lru_cache
def _model():
    return TextEmbedding(config.EMBED_MODEL, cache_dir=config.MODEL_CACHE)


def embed_passages(texts):
    return list(_model().passage_embed(texts))


def embed_query(text):
    return next(iter(_model().query_embed(text)))