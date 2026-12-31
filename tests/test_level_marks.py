"""가까운 레벨(1층 바닥 300과 GL 등)의 삼각형 표시가 서로 겹치지 않는지."""
import pytest

from conftest import ROOT  # noqa: F401  (경로 설정)

MARKS = ("levelmark", "levelmark-gl", "levelmark-ink")


@pytest.mark.parametrize("style", ["normal", "collage"])
def test_level_triangles_do_not_overlap(sample_model, monkeypatch, style):
    from elevation_ai import draw, jobs
    from test_sample import _read
    seen = []
    orig = draw.annotations

    def spy(r, scale, ann):
        res = list(orig(r, scale, ann))
        seen.append(res)
        return res
    monkeypatch.setattr(draw, "annotations", spy)
    parts, info, cfg = _read(sample_model)
    opts = dict(cfg=cfg, views=["동측입면"], scale=200, north=0.0, quality="보통", formats=["png"], style=style)
    jobs.make(parts, info, opts, log=lambda *a, **k: None)
    tris = [a[1] for a in seen[0] if a[0] == "poly" and a[2] in MARKS]
    assert len(tris) >= 3
    spans = sorted((min(p[1] for p in t), max(p[1] for p in t)) for t in tris)
    for (lo0, hi0), (lo1, hi1) in zip(spans, spans[1:]):
        assert hi0 <= lo1 + 1e-6, (spans)
    # 올린 삼각형은 실제 레벨과 선으로 이어져야 한다(1층 300 은 1:200에서 1.5 mm라 반드시 올라감)
    assert any(a[0] == "line" and a[-1] == "레벨" and len(a[1]) >= 2 and abs(a[1][-1][0] - a[1][-2][0]) < 1e-9
               and a[1][-1][1] > a[1][-2][1] for a in seen[0])
