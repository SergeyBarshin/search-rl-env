"""Настройка локальных модельных сервисов для агентного поиска."""

import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit

from .agent_search import CANDIDATES, HttpReranker, LocalAgentSearch
from .embeddings import HttpEmbeddings


def _loopback_url(value):
    url = urlsplit(value)
    try:
        loopback = ipaddress.ip_address(url.hostname).is_loopback
    except ValueError:
        loopback = url.hostname == "localhost"
    if (url.scheme != "http" or not loopback or url.username is not None or url.query or url.fragment):
        raise ValueError("Для поиска укажите локальный HTTP endpoint без авторизации в URL.")
    return value


def load_profile(path):
    return json.loads(Path(path).read_bytes()) if path is not None else {}


def load_encoder(http, settings):
    manifest = {key: settings[key] for key in ("model", "revision", "dimensions", "prefixes")}
    if (type(manifest["dimensions"]) is not int or manifest["dimensions"] <= 0
            or not isinstance(manifest["prefixes"], list) or len(manifest["prefixes"]) != 2
            or any(not isinstance(prefix, str) for prefix in manifest["prefixes"])
            or any(not isinstance(manifest[key], str) or not manifest[key].strip() for key in ("model", "revision"))):
        raise ValueError("Задайте модель, ревизию, размерность и два префикса эмбеддера.")
    return HttpEmbeddings(http, _loopback_url(settings["url"]), manifest=manifest)


def open_agent_search(snapshot, profile, http):
    settings = profile.get("encoder")
    rerank = profile.get("reranker")
    return LocalAgentSearch(
        snapshot, dense_path=profile.get("dense_path"), output_window=profile.get("output_window"),
        encoder=load_encoder(http, settings) if settings else None,
        reranker=HttpReranker(http, _loopback_url(rerank["url"]), model=rerank["model"], revision=rerank["revision"])
        if rerank else None, mode=profile.get("mode", "hybrid"),
        rerank_depth=profile.get("rerank_depth", CANDIDATES), default_top_k=profile.get("default_top_k", 5),
    )
