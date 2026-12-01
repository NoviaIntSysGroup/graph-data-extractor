"""Two-pass ridge/color/embedding path tracing — single source of truth for the CLI."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    pass

# Per-pixel cost floor — see its use in trace_lines() for why this is needed.
_MIN_STEP_COST = 0.01

# HSV-cylinder distance within which a pixel counts as the line's colour when snapping.
_SNAP_COLOR_DIST = 0.3


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

class TracerParams(BaseModel):
    """Full parameter set for the two-pass tracer.

    Fields marked "Infer from image" are the ones an AI agent should adjust
    by looking at the graph. All others can be left at their defaults.
    """

    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    # --- Agent should infer these from the image ---
    sigmas: list[float] = Field(
        default=[1.0, 2.0, 4.0, 8.0],
        description=(
            "Infer from image. Gaussian scales for ridge detection. "
            "Use [1,2,4] for thin sharp lines, [2,4,8] for thick or blurry."
        ),
    )
    bright_ridges: bool = Field(
        default=False,
        description=(
            "Infer from image. True if data lines are bright on a dark background, "
            "False for dark lines on a light background."
        ),
    )
    w_ridge: float = Field(
        default=3.0,
        description=(
            "Infer from image. Ridge attraction weight 0–20. "
            "Higher (8–15) for crisp well-defined lines, lower (1–4) for soft or noisy."
        ),
    )
    w_color: float = Field(
        default=3.0,
        description=(
            "Infer from image. Color attraction weight 0–20. "
            "Higher (6–12) if lines have distinct saturated colors, lower for grayscale."
        ),
    )
    w_emb: float = Field(
        default=0.0,
        description=(
            "Infer from image. Embedding attraction weight 0–20. Leave at 0 unless "
            "two or more lines share the same color and are distinguished only by "
            "style (e.g. solid vs. dashed) — color/ridge weights can't separate "
            "those, embeddings can. Costs a ResNet forward pass, so don't set it "
            "otherwise. 5-10 when it's actually needed."
        ),
    )
    color_sigma: float = Field(
        default=0.3,
        gt=0,
        description=(
            "Color similarity bandwidth in HSV-cylinder space. Lower separates "
            "similar colors better, higher tolerates faded or noisy lines. "
            "Must be > 0 — it's a Gaussian denominator."
        ),
    )

    # --- User configures once, leave at defaults unless you know better ---
    snap_radius: float = Field(
        default=8.0,
        ge=0,
        description=(
            "When the tracer opens, each agent waypoint on a line with a color moves "
            "to the middle of a patch of that color (dot, marker centre or centreline) "
            "within this many pixels of it (0 disables). Clicked points never move."
        ),
    )
    linear_only: bool = Field(
        default=False,
        description=(
            "Skip ridge/color tracing entirely — connect waypoints with straight "
            "line segments. Still uses the same shortest-path MST to decide which "
            "waypoints connect to which, just by pixel distance instead of image cost."
        ),
    )
    resnet_layer: int = Field(
        default=3,
        description="ResNet-50 layer to embed from: 2 (finer, 8px cells), 3 (default, 16px), or 4 (coarser, 32px).",
    )
    device: str = Field(
        default="cpu",
        description="Torch device for embedding computation.",
    )
    band_width: int = Field(
        default=2,
        description="Corridor margin around the coarse path in patch-cells (pass 2).",
    )
    use_rdp: bool = Field(
        default=True,
        description="Apply Ramer-Douglas-Peucker path simplification.",
    )
    rdp_epsilon: float = Field(
        default=2.5,
        description="RDP max pixel deviation from the simplified line.",
    )
    use_visvalingam: bool = Field(
        default=True,
        description="Apply Visvalingam-Whyatt path simplification.",
    )
    visvalingam_min_area: float = Field(
        default=100.0,
        description="Visvalingam minimum triangle area in px².",
    )


# ---------------------------------------------------------------------------
# Per-image feature cache
# ---------------------------------------------------------------------------

@dataclass
class PathfindingCache:
    """Pre-computed per-image features. Build once, reuse across every trace call."""

    ridge_strength: np.ndarray      # (H, W) float32, normalized [0, 1]
    pixels_hsv_cyl: np.ndarray      # (H*W, 3) float32
    emb_state: object | None   # EmbeddingState at runtime; typed loosely to avoid eager torch import
    image_hw: tuple[int, int]

    @classmethod
    def build(
        cls,
        image_rgb: np.ndarray,
        emb_state: object | None,
        params: TracerParams,
    ) -> PathfindingCache:
        from extractor.processing.ridge import multiscale_hessian_ridge  # lazy: torch pulls in DLLs

        h, w = image_rgb.shape[:2]
        gray = np.dot(image_rgb.astype(np.float32) / 255.0, [0.2989, 0.5870, 0.1140])
        strength = multiscale_hessian_ridge(
            gray, sigmas=params.sigmas, bright_ridges=params.bright_ridges
        )
        pixels_rgb = (image_rgb.astype(np.float32) / 255.0).reshape(-1, 3)
        return cls(
            ridge_strength=strength,
            pixels_hsv_cyl=rgb_to_hsv_cylinder(pixels_rgb),
            emb_state=emb_state,
            image_hw=(h, w),
        )

    def with_ridge(self, image_rgb: np.ndarray, params: TracerParams) -> PathfindingCache:
        """Recompute only ridge_strength (e.g. after a bright_ridges toggle),
        reusing the expensive emb_state/pixels_hsv_cyl already in this cache."""
        from extractor.processing.ridge import multiscale_hessian_ridge

        gray = np.dot(image_rgb.astype(np.float32) / 255.0, [0.2989, 0.5870, 0.1140])
        strength = multiscale_hessian_ridge(
            gray, sigmas=params.sigmas, bright_ridges=params.bright_ridges
        )
        return dataclasses.replace(self, ridge_strength=strength)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class PathResult:
    path: np.ndarray         # (N, 2) float64 [row, col], all sub-paths concatenated
    paths: list              # list[np.ndarray], one (N, 2) array per MST edge
    fine_cost: np.ndarray    # (H, W) float32 — for debug visualization
    coarse_cost: np.ndarray  # (H, W) float32, upsampled — for debug visualization
    coarse_path: np.ndarray  # (H, W) float32, upsampled — for debug visualization
    color_cost: np.ndarray   # (H, W) float32 — for debug visualization


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def trace_lines(
    waypoints: list[tuple[int, int]],
    cache: PathfindingCache,
    params: TracerParams,
    color: str | None = None,
) -> PathResult:
    """Two-pass path tracing through ordered pixel waypoints.

    Pass 1 — Dijkstra on the patch grid (ridge + color + embedding), MST connection.
    Pass 2 — Dijkstra at full pixel resolution inside a corridor around the coarse path.

    Parameters
    ----------
    waypoints:
        Ordered (row, col) pixel coordinates of points on one line.
    cache:
        Pre-computed per-image features (build once per image).
    params:
        Tracing weights and algorithm settings.
    color:
        The line's "#RRGGBB" colour; if None, the colours at the waypoints are used.

    Returns
    -------
    PathResult with the traced path and intermediate arrays for visualization.
    """
    from scipy.ndimage import binary_dilation  # noqa: PLC0415
    from scipy.sparse.csgraph import minimum_spanning_tree  # noqa: PLC0415
    from skimage.graph import MCP_Geometric, route_through_array  # noqa: PLC0415
    from skimage.measure import approximate_polygon  # noqa: PLC0415

    h, w = cache.image_hw
    emb = cache.emb_state

    # Default patch layout when no embedding state is available
    if emb is not None:
        gh, gw = emb.patch_grid_hw
        patch_size = emb.patch_size
        patch_offset = emb.patch_offset
    else:
        patch_size = 16
        patch_offset = 0
        gh = math.ceil(h / patch_size)
        gw = math.ceil(w / patch_size)

    empty = PathResult(
        path=np.empty((0, 2), dtype=np.float64),
        paths=[],
        fine_cost=np.zeros((h, w), dtype=np.float32),
        coarse_cost=np.zeros((h, w), dtype=np.float32),
        coarse_path=np.zeros((h, w), dtype=np.float32),
        color_cost=np.zeros((h, w), dtype=np.float32),
    )
    if len(waypoints) < 2:
        return empty
    if params.linear_only:
        return _trace_linear(waypoints, h, w)

    def _obs_dissim(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-8:
            return np.zeros_like(arr)
        return (1.0 - (arr - lo) / (hi - lo)).astype(np.float32)

    # --- Full-resolution dissimilarity maps ---
    d_ridge = _obs_dissim(cache.ridge_strength)

    pos_px_idx = np.array([r * w + c for r, c in waypoints], dtype=np.int64)
    color_refs = cache.pixels_hsv_cyl[pos_px_idx] if color is None else _hex_to_hsv_cylinder(color)
    color_dist = euclidean_min_dist(cache.pixels_hsv_cyl, color_refs)
    d_color = (
        1.0 - np.exp(-(color_dist ** 2) / (2.0 * params.color_sigma ** 2))
    ).reshape(h, w).astype(np.float32)

    # A small per-pixel floor keeps cost strictly increasing with path length
    # even where dissimilarity saturates to exactly 0 (e.g. a clean, uniformly
    # coloured line) — otherwise every route through that region is equally
    # "free" and Dijkstra/MST have nothing left to prefer the geometrically
    # shorter one, so ties get broken by array order instead of distance.
    fine_cost = (
        params.w_ridge * d_ridge + params.w_color * d_color + _MIN_STEP_COST
    ).astype(np.float32)

    # --- Patch-grid dissimilarity maps (pass 1) ---
    full_h, full_w = gh * patch_size, gw * patch_size

    def _to_patch(dissim: np.ndarray) -> np.ndarray:
        padded = np.ones((full_h, full_w), dtype=np.float32)
        padded[patch_offset:patch_offset + h, patch_offset:patch_offset + w] = dissim
        return padded.reshape(gh, patch_size, gw, patch_size).min(axis=(1, 3))

    d_ridge_patch = _to_patch(d_ridge)
    d_color_patch = _to_patch(d_color)

    if emb is not None and emb.patch_embeddings is not None and params.w_emb > 0:
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
        patch_emb = emb.patch_embeddings
        centered = F.normalize(patch_emb - patch_emb.mean(dim=0, keepdim=True), dim=-1)
        pos_patch_idx = np.array([
            min(r // patch_size, gh - 1) * gw + min(c // patch_size, gw - 1)
            for r, c in waypoints
        ], dtype=np.int64)
        emb_sim = torch.matmul(centered, centered[pos_patch_idx].T).max(dim=1).values.numpy()
        d_emb_patch = _obs_dissim(emb_sim).reshape(gh, gw)
    else:
        d_emb_patch = np.zeros((gh, gw), dtype=np.float32)

    coarse_cost = (
        params.w_ridge * d_ridge_patch
        + params.w_color * d_color_patch
        + params.w_emb * d_emb_patch
        + _MIN_STEP_COST
    ).astype(np.float32)

    # --- Pass 1: Dijkstra per waypoint on patch grid + MST ---
    patch_pts = [
        (min(r // patch_size, gh - 1), min(c // patch_size, gw - 1))
        for r, c in waypoints
    ]
    n = len(waypoints)
    cost_matrix = np.zeros((n, n), dtype=np.float64)
    mcp_list: list[MCP_Geometric] = []
    for i, start in enumerate(patch_pts):
        mcp = MCP_Geometric(coarse_cost, fully_connected=True)
        costs, _ = mcp.find_costs([start])
        mcp_list.append(mcp)
        for j, (pr, pc) in enumerate(patch_pts):
            if i != j:
                cost_matrix[i, j] = costs[pr, pc]

    # scipy's minimum_spanning_tree breaks cost ties by matrix (waypoint
    # click) order, not by real distance. Ties are common here because the
    # patch grid is coarse (16px cells): waypoints near each other — e.g.
    # several clicks fine-tuning one corner — routinely produce identical
    # costs even when they aren't in the exact same patch, and a tie
    # anywhere collapses the MST into a star around whichever waypoint
    # happens to be first, instead of the true nearest-neighbor tree. An
    # exact 0.0 tie is worse still: scipy's dense-matrix MST treats it as
    # "no edge" and drops it (with only two waypoints, silently discarding
    # the whole line). Break every tie by real pixel distance, with a nudge
    # far smaller than any genuine cost difference so it never changes the
    # outcome when costs actually differ.
    off_diagonal = ~np.eye(n, dtype=bool)
    wp = np.asarray(waypoints, dtype=np.float64)
    pixel_dist = np.linalg.norm(wp[:, None, :] - wp[None, :, :], axis=2)
    cost_matrix[off_diagonal] += 1e-6 + 1e-9 * pixel_dist[off_diagonal]

    mst_edges = list(zip(*minimum_spanning_tree(cost_matrix).nonzero(), strict=True))

    # scipy returns MST edges in whatever order its sparse matrix happens to
    # store them, not as a walk of the tree. Concatenating sub-paths in that
    # raw order can jump between unrelated waypoints (e.g. out to a corner,
    # then teleport across to another waypoint, then walk back) instead of
    # producing one continuous traced line. Re-order into a DFS walk so
    # consecutive edges always share — and continue from — the same point.
    edge_order = _order_mst_edges(mst_edges, n)

    # --- Pass 2: Fine Dijkstra within corridor per MST edge ---
    sub_paths: list[np.ndarray] = []
    coarse_path_patch = np.zeros((gh, gw), dtype=np.float32)

    for i, j in edge_order:
        r0 = int(np.clip(round(waypoints[i][0]), 0, h - 1))
        c0 = int(np.clip(round(waypoints[i][1]), 0, w - 1))
        r1 = int(np.clip(round(waypoints[j][0]), 0, h - 1))
        c1 = int(np.clip(round(waypoints[j][1]), 0, w - 1))

        coarse_path = mcp_list[i].traceback(patch_pts[j])
        for pr, pc in coarse_path:
            coarse_path_patch[pr, pc] = 1.0

        patch_mask = np.zeros((gh, gw), dtype=bool)
        for pr, pc in coarse_path:
            patch_mask[pr, pc] = True
        if params.band_width > 0:
            struct = np.ones(
                (2 * params.band_width + 1, 2 * params.band_width + 1), dtype=bool
            )
            patch_mask = binary_dilation(patch_mask, structure=struct)

        mask_up = np.repeat(np.repeat(patch_mask, patch_size, axis=0), patch_size, axis=1)
        pixel_mask = mask_up[patch_offset:patch_offset + h, patch_offset:patch_offset + w]
        masked_cost = np.where(pixel_mask, fine_cost, np.float32(1e18))
        masked_cost[r0, c0] = fine_cost[r0, c0]
        masked_cost[r1, c1] = fine_cost[r1, c1]

        fine_path, _ = route_through_array(
            masked_cost, (r0, c0), (r1, c1), fully_connected=True, geometric=True
        )
        pts = np.array(fine_path, dtype=np.float64)

        if params.use_visvalingam and len(pts) > 2:
            pts = _visvalingam_simplify(pts, params.visvalingam_min_area)
        if params.use_rdp and len(pts) >= 3:
            pts = approximate_polygon(pts, tolerance=params.rdp_epsilon)

        sub_paths.append(pts)

    path = (
        np.vstack(sub_paths)
        if sub_paths
        else np.empty((0, 2), dtype=np.float64)
    )

    # Upsample coarse arrays to image size for visualization
    def _upsample(arr: np.ndarray) -> np.ndarray:
        up = np.repeat(np.repeat(arr, patch_size, axis=0), patch_size, axis=1)
        return up[patch_offset:patch_offset + h, patch_offset:patch_offset + w]

    return PathResult(
        path=path,
        paths=sub_paths,
        fine_cost=fine_cost,
        coarse_cost=_upsample(coarse_cost),
        coarse_path=_upsample(coarse_path_patch),
        color_cost=d_color,
    )


def snap_to_color(
    image_rgb: np.ndarray,
    waypoints: list[tuple[int, int]],
    color: str,
    params: TracerParams,
) -> list[tuple[int, int]]:
    """Move each estimated (row, col) waypoint to the middle of a nearby patch of the line's `color`.

    The target is the nearest pixel within `params.snap_radius` that is less than 1 px short
    of the greatest depth there (a marker's centre, a line's centreline). If its patch
    spans at most the radius (a dot), the patch's centre is used. No match: stays put.
    """
    from scipy.ndimage import distance_transform_edt, find_objects, label  # noqa: PLC0415

    radius = params.snap_radius
    if radius <= 0:
        return waypoints
    h, w = image_rgb.shape[:2]
    reference = _hex_to_hsv_cylinder(color)
    margin = 2 * math.ceil(radius)  # patch depths are measured this far around a waypoint
    snapped = []
    for row, col in waypoints:
        top, left = max(row - margin, 0), max(col - margin, 0)
        crop = image_rgb[top:min(row + margin + 1, h), left:min(col + margin + 1, w)]
        pixels = rgb_to_hsv_cylinder(crop.reshape(-1, 3).astype(np.float32) / 255.0)
        matches = np.linalg.norm(pixels - reference, axis=1) < _SNAP_COLOR_DIST
        matches = matches.reshape(crop.shape[:2])
        # Each matching pixel's distance to the patch edge; the padding bounds patches at the crop.
        depth = distance_transform_edt(np.pad(matches, 1))[1:-1, 1:-1]
        rows, cols = np.indices(depth.shape)
        dist = np.hypot(rows + top - row, cols + left - col)
        reachable = (dist <= radius) & (depth > 0)
        if not reachable.any():
            snapped.append((row, col))
            continue
        deep = reachable & (depth > depth[reachable].max() - 1)
        r, c = np.unravel_index(np.argmin(np.where(deep, dist, np.inf)), depth.shape)
        patches, _ = label(matches, structure=np.ones((3, 3)))
        patch = patches[r, c]
        if all(s.stop - s.start <= radius for s in find_objects(patches)[patch - 1]):
            r, c = np.argwhere(patches == patch).mean(axis=0).round()
        snapped.append((int(r) + top, int(c) + left))
    return snapped


def _trace_linear(waypoints: list[tuple[int, int]], h: int, w: int) -> PathResult:
    """Straight-line connection between waypoints, routed by the same
    shortest-path MST as the traced mode — just using pixel distance as the
    edge cost instead of ridge/color dissimilarity, since a straight line has
    no image cost to minimize."""
    from scipy.sparse.csgraph import minimum_spanning_tree  # noqa: PLC0415

    n = len(waypoints)
    wp = np.asarray(waypoints, dtype=np.float64)
    dist_matrix = np.linalg.norm(wp[:, None, :] - wp[None, :, :], axis=2)
    # scipy's dense-matrix MST treats an exact 0.0 entry as "no edge" (see the
    # same fix in trace_lines above) — nudge it so duplicate/coincident
    # waypoints still connect.
    dist_matrix[~np.eye(n, dtype=bool)] += 1e-6
    mst_edges = list(zip(*minimum_spanning_tree(dist_matrix).nonzero(), strict=True))
    edge_order = _order_mst_edges(mst_edges, n)
    sub_paths = [wp[[i, j]] for i, j in edge_order]
    path = np.vstack(sub_paths) if sub_paths else np.empty((0, 2), dtype=np.float64)
    zeros = np.zeros((h, w), dtype=np.float32)
    return PathResult(
        path=path, paths=sub_paths, fine_cost=zeros, coarse_cost=zeros,
        coarse_path=zeros, color_cost=zeros,
    )


# ---------------------------------------------------------------------------
# Shared helpers (used by pathfinding and embedding_similarity overlay)
# ---------------------------------------------------------------------------

def _order_mst_edges(mst_edges: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    """DFS walk of the MST into a directed edge sequence that always chains.

    Builds the full Euler tour of the tree (every edge walked once forward,
    once back — always continuous, always covers every edge, by
    construction), then trims the redundant trailing suffix: as long as the
    last edge still has an earlier occurrence in the list, closing the loop
    back to it isn't needed, so it can be dropped. Trimming only ever
    removes a suffix of an already-continuous walk, so the result stays
    continuous. For a simple path (every waypoint has degree <= 2 — the
    normal case for a single traced line) this trims down to exactly the
    n-1 edges with no doubling at all; a genuine branch point keeps the
    minimum backtracking needed to reach every branch without ever jumping.
    """
    adjacency: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, j in mst_edges:
        adjacency[i].append(j)
        adjacency[j].append(i)

    start = next((v for v in range(n) if len(adjacency[v]) == 1), 0)
    order: list[tuple[int, int]] = []

    def dfs(u: int, parent: int) -> None:
        for v in adjacency[u]:
            if v == parent:
                continue
            order.append((u, v))
            dfs(v, u)
            order.append((v, u))

    dfs(start, -1)

    edge_counts: dict[frozenset[int], int] = {}
    for u, v in order:
        edge_counts[frozenset((u, v))] = edge_counts.get(frozenset((u, v)), 0) + 1
    while len(order) > 1 and edge_counts[frozenset(order[-1])] > 1:
        edge_counts[frozenset(order[-1])] -= 1
        order.pop()

    return order


def rgb_to_hsv_cylinder(pixels_rgb: np.ndarray) -> np.ndarray:
    """(N, 3) float32 RGB [0, 1] → (N, 3) HSV-cylinder [s·cos(2πh), s·sin(2πh), v]."""
    r, g, b = pixels_rgb[:, 0], pixels_rgb[:, 1], pixels_rgb[:, 2]
    v = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    c = v - mn
    s = np.where(v > 1e-8, c / np.where(v > 1e-8, v, 1.0), 0.0)

    h = np.zeros(len(pixels_rgb), dtype=np.float32)
    m = c > 1e-8
    mr = m & (v == r)
    mg = m & (v == g) & ~mr
    mb = m & (v == b) & ~mr & ~mg
    h[mr] = ((g[mr] - b[mr]) / c[mr]) % 6.0
    h[mg] = (b[mg] - r[mg]) / c[mg] + 2.0
    h[mb] = (r[mb] - g[mb]) / c[mb] + 4.0
    h /= 6.0

    angle = 2.0 * math.pi * h
    return np.stack([s * np.cos(angle), s * np.sin(angle), v], axis=1).astype(np.float32)


def _hex_to_hsv_cylinder(color: str) -> np.ndarray:
    """'#RRGGBB' → (1, 3) HSV-cylinder."""
    rgb = np.array([[int(color[i:i + 2], 16) for i in (1, 3, 5)]], dtype=np.float32) / 255.0
    return rgb_to_hsv_cylinder(rgb)


def euclidean_min_dist(pixels: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each pixel to any query. Returns (H*W,)."""
    sq = (
        (pixels ** 2).sum(axis=1, keepdims=True)
        + (queries ** 2).sum(axis=1)
        - 2.0 * pixels @ queries.T
    )
    return np.sqrt(np.maximum(sq.min(axis=1), 0.0))


def _visvalingam_simplify(points: np.ndarray, min_area: float) -> np.ndarray:
    pts = [tuple(p) for p in points]
    if len(pts) <= 2:
        return points

    def _area(a, b, c) -> float:
        return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))

    while len(pts) > 2:
        areas = [_area(pts[i - 1], pts[i], pts[i + 1]) for i in range(1, len(pts) - 1)]
        smallest = min(areas)
        if smallest >= min_area:
            break
        pts.pop(areas.index(smallest) + 1)

    return np.array(pts)
