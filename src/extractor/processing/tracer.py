"""Thin wrapper: loads embedding backend, builds cache, runs trace_lines."""
from __future__ import annotations

import numpy as np

from extractor.processing.pathfinding import PathfindingCache, PathResult, TracerParams, trace_lines


def build_cache(image_rgb: np.ndarray, params: TracerParams) -> PathfindingCache:
    """Embed the image with ResNet (if needed) and build the pathfinding cache."""
    emb_state = None
    if params.w_emb > 0:
        from extractor.processing.embeddings import ResNetEmbedder  # lazy: pulls in torch

        embedder = ResNetEmbedder(params.resnet_layer)
        embedder.load(params.device)
        emb_state = embedder.embed(image_rgb)
    return PathfindingCache.build(image_rgb, emb_state, params)


def trace(
    image_rgb: np.ndarray,
    waypoints: list[tuple[int, int]],
    params: TracerParams,
    cache: PathfindingCache | None = None,
    color: str | None = None,
) -> PathResult:
    """Trace a single line through ordered waypoints.

    If *cache* is None it is built automatically (expensive on first call).
    Pass a pre-built cache to avoid re-computing features across multiple lines.
    """
    if cache is None:
        cache = build_cache(image_rgb, params)
    return trace_lines(waypoints, cache, params, color)
