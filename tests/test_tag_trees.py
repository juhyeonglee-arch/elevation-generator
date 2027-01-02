"""재료 번호 동그라미가 나무(모델 나무 면 또는 콜라주 나무 그림) 위에 놓이지 않는지."""
import numpy as np
import pytest
from shapely.geometry import box

from conftest import ROOT  # noqa: F401  (경로 설정)


def _r(polys_by_cat, sprites=None):
    r = dict(px=0.02, W=500, H=400, u0=0.0, vtop=8.0,
             layer_polys={f"L{i}": dict(cat=c, polys=ps) for i, (c, ps) in enumerate(polys_by_cat.items())})
    if sprites is not None:
        r["collage"] = dict(sprites=sprites)
    return r


def test_tree_face_blocks_tag_wall_does_not():
    from elevation_ai import draw
    r = _r({"수목": [box(100, 100, 200, 200)], "콘크리트": [box(300, 0, 480, 400)]})
    P = draw.Paper(r, 200)
    x, y = P.px(150, 150)
    assert draw._tag_hits_drawing(r, P, x, y)          # 나무 한가운데
    x, y = P.px(390, 150)
    assert not draw._tag_hits_drawing(r, P, x, y)      # 벽 위는 괜찮음
    x, y = P.px(250, 350)
    assert not draw._tag_hits_drawing(r, P, x, y)      # 빈 곳


def test_collage_tree_sprite_blocks_tag():
    from elevation_ai import draw
    spr = np.zeros((400, 500, 4), np.uint8)
    spr[50:150, 20:120, 3] = 255
    r = _r({}, sprites=spr)
    P = draw.Paper(r, 200)
    assert draw._tag_hits_drawing(r, P, *P.px(70, 100))
    assert not draw._tag_hits_drawing(r, P, *P.px(300, 300))


@pytest.mark.parametrize("style", ["normal", "collage"])
def test_sample_tags_not_on_trees(sample_model, monkeypatch, style):
    """합성 모델 동측: 위로 뺀 번호(지시선 있는 것)가 나무와 겹치지 않는다."""
    from elevation_ai import draw, jobs
    from test_sample import _read
    seen = []
    orig = draw.annotations

    def spy(r, scale, ann):
        res = list(orig(r, scale, ann))
        seen.append((r, scale, res))
        return res
    monkeypatch.setattr(draw, "annotations", spy)
    parts, info, cfg = _read(sample_model)
    opts = dict(cfg=cfg, views=["동측입면"], scale=200, north=0.0, quality="보통", formats=["png"], style=style)
    jobs.make(parts, info, opts, log=lambda *a, **k: None)
    r, scale, items = seen[0]
    P = draw.Paper(r, scale)
    dots = [a for a in items if a[0] == "dot"]
    assert dots, "지시선 번호가 없음(시험 모델이 바뀌었나?)"
    for a in items:
        if a[0] == "tag" and any(abs(d[1] - a[1]) < 6 for d in dots):
            assert not draw._tag_hits_drawing(r, P, a[1], a[2], rad=2.3), a


def test_free_tag_y_climbs_just_above_tree():
    """나무에 막히면 건물 위 번호 줄까지 곧장 가지 않고, 나무 바로 위 빈 곳에 둔다."""
    from elevation_ai import draw
    r = _r({"수목": [box(100, 200, 200, 300)]})  # 픽셀 y 200~300 (종이 위쪽이 작은 y)
    P = draw.Paper(r, 200)
    x, y0 = P.px(150, 280)
    ytag = y0 + 100
    y = draw._free_tag_y(r, P, x, y0, ytag)
    assert not draw._tag_hits_drawing(r, P, x, y)
    top = P.px(150, 200)[1]                       # 나무 윗변의 종이 y
    assert top < y < top + 2.8 + 1.5               # 동그라미 반지름 + 한 칸 안쪽
    assert draw._free_tag_y(r, P, x, y0, y0 + 1.0) == y0 + 1.0  # 빈 곳이 없으면 번호 줄


@pytest.mark.parametrize("style", ["normal", "collage"])
def test_sample_east_100_leaders_stay_short(sample_model, monkeypatch, style):
    """1:100 동측: 옆의 높은 건물 때문에 금속 번호 지시선이 종이 절반을 가로지르던 문제."""
    from elevation_ai import draw, jobs
    from test_sample import _read
    seen = []
    orig = draw.annotations
    monkeypatch.setattr(draw, "annotations", lambda r, s, a: seen.append(list(orig(r, s, a))) or seen[-1])
    parts, info, cfg = _read(sample_model)
    opts = dict(cfg=cfg, views=["동측입면"], scale=100, north=0.0, quality="보통", formats=["png"], style=style)
    jobs.make(parts, info, opts, log=lambda *a, **k: None)
    leaders = [a[1] for a in seen[0] if a[0] == "line" and a[-1] == "재료표"]
    assert leaders
    for pts in leaders:
        assert abs(pts[-1][1] - pts[0][1]) < 60, pts
