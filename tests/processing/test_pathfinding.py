"""Tests for the cost maps and two-pass tracer in processing/pathfinding.py.

Uses small synthetic images and w_emb=0 throughout so no ResNet/torch pass
is ever triggered (see TracerParams.w_emb docs / tracer.build_cache).
"""
from __future__ import annotations

import numpy as np
import pytest

from extractor.processing.pathfinding import (
    PathfindingCache,
    TracerParams,
    euclidean_min_dist,
    rgb_to_hsv_cylinder,
    snap_to_color,
    trace_lines,
)

PATCH_SIZE = 16  # default patch size when no embedding state is supplied


def _noise_image(h: int = 64, w: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _horizontal_line_image(h: int = 80, w: int = 220, thickness: int = 2) -> np.ndarray:
    """White background with a uniform black horizontal line across the full width."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    mid = h // 2
    img[mid - thickness:mid + thickness + 1, :] = 0
    return img


def _l_shape_image(h: int = 100, w: int = 100, thickness: int = 2) -> np.ndarray:
    """White background with a black line bending 90 degrees at (h//2, 20)."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    mid = h // 2
    img[10:mid + 1, 20 - thickness:20 + thickness + 1] = 0  # vertical arm
    img[mid - thickness:mid + thickness + 1, 20:w - 10] = 0  # horizontal arm
    return img


def _diagonal_line_image(h: int = 80, w: int = 80, thickness: int = 1) -> np.ndarray:
    """White background with a black diagonal line from (0, 0) to (h-1, w-1)."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for row in range(h):
        col = round(row * (w - 1) / (h - 1))
        lo, hi = max(0, col - thickness), min(w, col + thickness + 1)
        img[row, lo:hi] = 0
    return img


def _cache(image: np.ndarray, params: TracerParams) -> PathfindingCache:
    return PathfindingCache.build(image, emb_state=None, params=params)


def _trace_raw(waypoints, cache, params):
    """trace_lines with simplification off, so path steps are true pixel steps."""
    raw = params.model_copy(update={"use_rdp": False, "use_visvalingam": False})
    return trace_lines(waypoints, cache, raw)


def _degrees(result) -> dict[tuple[float, float], int]:
    degree: dict[tuple[float, float], int] = {}
    for seg in result.paths:
        degree[tuple(seg[0])] = degree.get(tuple(seg[0]), 0) + 1
        degree[tuple(seg[-1])] = degree.get(tuple(seg[-1]), 0) + 1
    return degree


def _assert_continuous(result) -> None:
    """No two consecutive points in the concatenated path are more than one
    pixel step apart — i.e. no "teleport" between unrelated segments."""
    if len(result.path) < 2:
        return
    steps = np.linalg.norm(np.diff(result.path, axis=0), axis=1)
    assert steps.max() <= np.sqrt(2) + 1e-6, steps.max()


# ---------------------------------------------------------------------------
# Cost map construction
# ---------------------------------------------------------------------------

class TestPathfindingCacheBuild:
    def test_shapes_and_dtypes(self):
        h, w = 48, 40
        cache = _cache(_noise_image(h, w), TracerParams())
        assert cache.ridge_strength.shape == (h, w)
        assert cache.ridge_strength.dtype == np.float32
        assert cache.pixels_hsv_cyl.shape == (h * w, 3)
        assert cache.pixels_hsv_cyl.dtype == np.float32
        assert cache.image_hw == (h, w)

    def test_ridge_strength_normalized_and_peaks_on_the_line(self):
        h, w = 80, 80
        cache = _cache(_diagonal_line_image(h, w), TracerParams(bright_ridges=False))
        assert cache.ridge_strength.min() >= 0.0
        assert cache.ridge_strength.max() == pytest.approx(1.0)
        # A pixel sitting on the drawn line should rank among the strongest
        # ridge responses in its row.
        row = 40
        on_line_col = round(row * (w - 1) / (h - 1))
        assert cache.ridge_strength[row, on_line_col] == cache.ridge_strength[row].max()

    def test_emb_state_none_when_w_emb_zero(self):
        cache = _cache(_noise_image(), TracerParams(w_emb=0.0))
        assert cache.emb_state is None


class TestHsvCylinder:
    def test_known_colors(self):
        pixels = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0], [0.5, 0.5, 0.5]],
            dtype=np.float32,
        )
        cyl = rgb_to_hsv_cylinder(pixels)
        assert cyl.shape == (6, 3)
        # Pure colors are fully saturated: radius s == 1
        radii = np.hypot(cyl[:3, 0], cyl[:3, 1])
        np.testing.assert_allclose(radii, 1.0, atol=1e-5)
        # White, black, gray are achromatic: radius s == 0
        np.testing.assert_allclose(np.hypot(cyl[3:, 0], cyl[3:, 1]), 0.0, atol=1e-5)
        # Value channel tracks max(r, g, b)
        np.testing.assert_allclose(cyl[:, 2], pixels.max(axis=1), atol=1e-5)


class TestEuclideanMinDist:
    def test_picks_distance_to_nearest_of_several_queries(self):
        pixels = np.array([[0, 0], [10, 0], [5, 0]], dtype=np.float32)
        queries = np.array([[0, 0], [5, 0], [100, 0]], dtype=np.float32)
        dist = euclidean_min_dist(pixels, queries)
        np.testing.assert_allclose(dist, [0.0, 5.0, 0.0], atol=1e-5)


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------

class TestTraceLinesDegenerateInputs:
    @pytest.mark.parametrize("waypoints", [[], [(5, 5)]], ids=["empty", "single"])
    def test_returns_empty_result(self, waypoints):
        cache = _cache(_noise_image(), TracerParams())
        result = trace_lines(waypoints, cache, TracerParams())
        assert result.path.shape == (0, 2)
        assert result.paths == []

    def test_identical_waypoints_do_not_crash(self):
        params = TracerParams()
        cache = _cache(_noise_image(), params)
        result = trace_lines([(20, 20), (20, 20)], cache, params)
        assert len(result.paths) == 1
        np.testing.assert_array_equal(result.path[0], [20, 20])
        np.testing.assert_array_equal(result.path[-1], [20, 20])


class TestTraceLinesFormsCorrectSpanningTree:
    """trace_lines must connect every waypoint into a correct, continuous
    minimum-cost tree, independent of click order. This single behavior is
    what several distinct bugs broke, each in scenarios where the coarse
    patch-grid cost between two waypoints comes out to exactly 0.0:

    - scipy's MST treats an exact 0.0 entry in a dense matrix as "no edge",
      so same-patch waypoints could vanish from the tree entirely.
    - a fully-saturated (zero-cost) region — e.g. a clean, uniformly
      coloured line — makes every route through it equally "free", so ties
      got broken by click order instead of geometric distance, collapsing
      waypoints into a star around whichever one was clicked first.
    - the fix for that first went through two narrower forms before landing
      here: first a flat-constant nudge (reintroduced the same star-collapse
      whenever several waypoints shared one patch cell), then a nudge scoped
      to exact-zero pairs only (missed the same collapse when patch-grid
      quantization tied two DIFFERENT nonzero costs — e.g. several clicks
      scattered around a corner, spanning more than one patch cell). The
      real fix breaks every tie by real pixel distance, not just zero ones.
    - the exported path used to concatenate MST edges in scipy's raw,
      non-walk order, "teleporting" between segments that shared an
      endpoint but weren't listed consecutively — checked here by
      _assert_continuous on every scenario.
    """

    def _params(self, **overrides) -> TracerParams:
        defaults = dict(w_ridge=8.0, w_color=0.0, w_emb=0.0, bright_ridges=False)
        return TracerParams(**{**defaults, **overrides})

    def _assert_simple_chain(self, waypoints, cache, params) -> None:
        """Every waypoint reached exactly once, forming one unbranched line."""
        result = _trace_raw(waypoints, cache, params)
        assert len(result.paths) == len(waypoints) - 1
        assert max(_degrees(result).values()) <= 2
        _assert_continuous(result)

    @pytest.mark.parametrize(
        "waypoints",
        [
            [(2, 2), (60, 60)],  # different patch cells — baseline
            [(2, 2), (10, 10)],  # same 16x16 patch cell — the scipy zero-edge bug
            [(0, 0), (63, 63)],  # extreme corners
        ],
        ids=["different-patches", "same-patch-cell", "corners"],
    )
    def test_two_waypoint_pair_connects(self, waypoints):
        cache = _cache(_noise_image(), self._params())
        self._assert_simple_chain(waypoints, cache, self._params())

    @pytest.mark.parametrize(
        "click_order", [(0, 1, 2, 3, 4, 5), (3, 0, 5, 1, 4, 2), (5, 4, 3, 2, 1, 0), (2, 5, 0, 4, 1, 3)],
    )
    def test_several_waypoints_clustered_in_one_patch_cell(self, click_order):
        # A curve traced with several close clicks fine-tuning one tight
        # corner — all points share a single patch cell.
        curve = [(2, 2), (4, 6), (7, 9), (11, 10), (14, 9), (15, 5)]
        assert len({(r // PATCH_SIZE, c // PATCH_SIZE) for r, c in curve}) == 1
        cache = _cache(_noise_image(64, 64), self._params())
        self._assert_simple_chain([curve[i] for i in click_order], cache, self._params())

    @pytest.mark.parametrize(
        "click_order", [(0, 1, 2, 3, 4), (2, 0, 4, 1, 3)], ids=["sorted", "scrambled"],
    )
    def test_scrambled_click_order_on_a_saturated_line(self, click_order):
        # A clean, uniformly-coloured line saturates dissimilarity to
        # exactly 0 along its whole length — every route is equally "free"
        # unless the tie-break correctly falls back to geometric distance.
        h, w = 80, 220
        cols = [140, 5, 185, 50, 95]  # spaced further apart than one patch
        params = self._params(w_ridge=10.0)
        cache = _cache(_horizontal_line_image(h, w), params)
        waypoints = [(h // 2, cols[i]) for i in click_order]
        self._assert_simple_chain(waypoints, cache, params)

    @pytest.mark.parametrize(
        "waypoints",
        [
            [(10, 20), (50, 90), (50, 20)],
            [(50, 90), (10, 20), (50, 20)],
            [(50, 20), (10, 20), (50, 90)],
            [(10, 20), (50, 20), (50, 90)],
        ],
        ids=["start-end-corner", "end-start-corner", "corner-start-end", "start-corner-end"],
    )
    def test_corner_added_out_of_click_order(self, waypoints):
        # The exact scenario a human hits in the GUI: two endpoints are
        # clicked first (producing a straight shortcut between them), then a
        # third point is clicked at the bend to fix it — the corner ends up
        # adjacent to both endpoints in the tree, but not in click order.
        params = self._params()
        cache = _cache(_l_shape_image(100, 100), params)
        self._assert_simple_chain(waypoints, cache, params)

    def test_corner_fine_tuned_with_several_points_across_multiple_patches(self):
        # Fine-tuning a bend with several clicks scattered around it, wide
        # enough to span more than one 16x16 patch cell — patch-grid
        # quantization can still tie two DIFFERENT (non-same-patch) pairs at
        # the exact same nonzero cost, which collapses the MST into a star
        # just like the same-patch case above, but isn't caught by a
        # same-patch-only fix.
        h, w = 100, 100
        params = self._params()
        cache = _cache(_l_shape_image(h, w), params)
        mid = h // 2
        start, end = (10, 20), (mid, w - 10)
        corner_pts = [(mid - 6, 20), (mid - 2, 21), (mid, 20), (mid + 1, 24), (mid + 2, 28)]
        assert len({(r // PATCH_SIZE, c // PATCH_SIZE) for r, c in corner_pts}) > 1

        for waypoints in (
            [start, end, *corner_pts],
            [start, *corner_pts, end],
            [*corner_pts, start, end],
            [end, start, *corner_pts[::-1]],
        ):
            self._assert_simple_chain(waypoints, cache, params)

    def test_branching_topology_reaches_every_point_without_teleporting(self):
        # A genuine branch point (degree 3) can't be drawn as a single
        # non-repeating line, so this can't use _assert_simple_chain — but
        # the walk must still double back through the branch point rather
        # than jump past it, and reach every waypoint.
        params = self._params()
        cache = _cache(_noise_image(96, 96), params)
        waypoints = [(2, 2), (3, 5), (10, 12), (14, 1), (80, 80), (85, 90)]
        result = _trace_raw(waypoints, cache, params)
        assert len(result.paths) >= len(waypoints) - 1
        _assert_continuous(result)
        visited = {pt for seg in result.paths for pt in (tuple(seg[0]), tuple(seg[-1]))}
        for wp in waypoints:
            assert wp in visited


class TestTraceLinesFollowsActualLine:
    """End-to-end sanity check that the traced path follows real image structure."""

    def test_trace_follows_diagonal_line(self):
        h, w = 80, 80
        image = _diagonal_line_image(h, w, thickness=1)
        params = TracerParams(w_ridge=8.0, w_color=0.0, w_emb=0.0, bright_ridges=False)
        cache = _cache(image, params)
        waypoints = [(1, round(1 * (w - 1) / (h - 1))), (h - 2, round((h - 2) * (w - 1) / (h - 1)))]
        result = trace_lines(waypoints, cache, params)
        assert result.path.shape[0] > 0
        for row, col in result.path:
            expected_col = row * (w - 1) / (h - 1)
            assert abs(col - expected_col) <= 3, (row, col, expected_col)


class TestTraceLinesLinearOnly:
    """linear_only skips ridge/color tracing but must still connect waypoints
    via the same shortest-path MST as traced mode — by pixel distance rather
    than image cost, since a straight line has no image cost to minimize."""

    def _params(self, **overrides) -> TracerParams:
        return TracerParams(linear_only=True, **overrides)

    def test_two_waypoints_produce_a_straight_segment(self):
        cache = _cache(_noise_image(), self._params())
        result = trace_lines([(5, 5), (50, 60)], cache, self._params())
        assert len(result.paths) == 1
        np.testing.assert_array_equal(result.paths[0], [[5, 5], [50, 60]])

    def test_connects_by_pixel_distance_regardless_of_image_or_click_order(self):
        # Image has real ridge structure (an L-shaped line) but linear mode
        # must ignore it and connect purely by pixel distance.
        h, w = 100, 100
        cache = _cache(_l_shape_image(h, w), self._params())
        waypoints = [(50, 90), (10, 20), (50, 20)]
        result = trace_lines(waypoints, cache, self._params())
        assert len(result.paths) == len(waypoints) - 1
        assert max(_degrees(result).values()) <= 2
        for seg in result.paths:
            assert len(seg) == 2  # a straight jump, not a pixel-stepped walk

    def test_identical_waypoints_do_not_crash(self):
        cache = _cache(_noise_image(), self._params())
        result = trace_lines([(20, 20), (20, 20)], cache, self._params())
        assert len(result.paths) == 1
        np.testing.assert_array_equal(result.path[0], [20, 20])
        np.testing.assert_array_equal(result.path[-1], [20, 20])

    def test_cost_maps_are_flat_zero(self):
        cache = _cache(_noise_image(40, 30), self._params())
        result = trace_lines([(1, 1), (30, 20)], cache, self._params())
        assert result.fine_cost.shape == (40, 30)
        assert np.all(result.fine_cost == 0.0)


@pytest.mark.parametrize("bright", [False, True], ids=["dark-on-light", "light-on-dark"])
def test_ridge_strength_favors_lines_over_dots(bright):
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[:, 30:33] = 0       # vertical line
    img[10:13, 5:8] = 0     # small dot, like a marker or a glyph
    if bright:
        img = 255 - img
    ridge = _cache(img, TracerParams(sigmas=[1.0, 2.0, 4.0], bright_ridges=bright)).ridge_strength
    assert ridge[40, 31] == pytest.approx(1.0)
    assert ridge[11, 6] < 0.1


def _marker_image() -> np.ndarray:
    """A pale blue line at row 40 with a black-outlined square marker centred at column 60."""
    img = np.full((80, 120, 3), 255, dtype=np.uint8)
    img[39:42, :] = (150, 190, 235)
    img[33:48, 53:68] = 0
    img[35:46, 55:66] = (150, 190, 235)
    return img


@pytest.mark.parametrize("estimate", [(36, 56), (44, 64), (33, 60)])
def test_snap_to_color_centres_on_the_marker_fill(estimate):
    row, col = snap_to_color(_marker_image(), [estimate], "#96BEEB", TracerParams())[0]
    assert abs(row - 40) <= 1 and abs(col - 60) <= 1


@pytest.mark.parametrize("estimate", [(37, 27), (44, 32), (40, 36)])
def test_snap_to_color_centres_on_a_dot(estimate):
    img = np.full((80, 120, 3), 255, dtype=np.uint8)
    rows, cols = np.indices(img.shape[:2])
    for col in (30, 46):
        img[np.hypot(rows - 40, cols - col) <= 2.5] = 0
    assert snap_to_color(img, [estimate], "#000000", TracerParams()) == [(40, 30)]


def test_snap_to_color_moves_onto_the_line_without_sliding_along_it():
    assert snap_to_color(_marker_image(), [(45, 20)], "#96BEEB", TracerParams())[0] == (40, 20)


def test_snap_to_color_leaves_waypoints_without_a_match_or_when_disabled():
    img = _marker_image()
    far = [(5, 20)]  # 34 px from the line
    assert snap_to_color(img, far, "#96BEEB", TracerParams()) == far
    assert snap_to_color(img, [(45, 20)], "#FF0000", TracerParams()) == [(45, 20)]
    assert snap_to_color(img, [(45, 20)], "#96BEEB", TracerParams(snap_radius=0)) == [(45, 20)]


def test_trace_starts_and_ends_on_the_given_waypoints():
    params = TracerParams(w_emb=0.0, w_ridge=10.0, w_color=0.0)
    cache = _cache(_horizontal_line_image(), params)
    result = _trace_raw([(36, 10), (44, 200)], cache, params)
    assert tuple(result.path[0]) == (36, 10)
    assert tuple(result.path[-1]) == (44, 200)
