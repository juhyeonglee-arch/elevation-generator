"""왼쪽 높이 치수 글자가 짧은 구간에서도 서로 겹치지 않는지."""
import pytest

from conftest import ROOT  # noqa: F401  (경로 설정)


def _overlaps(centers, lengths, gap):
    iv = sorted((c - l / 2, c + l / 2) for c, l in zip(centers, lengths))
    return any(a[1] + gap - 1e-9 > b[0] for a, b in zip(iv, iv[1:]))


def test_spread_keeps_free_labels_in_place():
    from elevation_ai.draw import spread_labels
    c = [10.0, 40.0, 80.0]
    assert spread_labels(c, [5, 5, 5]) == pytest.approx(c)


def test_spread_separates_crowded_labels():
    from elevation_ai.draw import spread_labels
    # 1,500 / 2,100 / 1,200 처럼 짧은 층이 이어진 경우(1:200에서 몇 mm)
    c = [50.0, 51.5, 53.0, 54.0, 90.0]
    L = [5.5] * 5
    res = spread_labels(c, L, gap=1.0)
    assert not _overlaps(res, L, 1.0)
    assert res[-1] == pytest.approx(90.0)  # 멀리 있는 것은 그대로
    assert res == sorted(res)  # 순서 유지
    assert sum(res[:4]) / 4 == pytest.approx(sum(c[:4]) / 4)  # 묶음은 원래 자리 가운데


@pytest.mark.parametrize("style", ["normal", "collage"])
def test_dim_texts_do_not_overlap_on_sample(sample_model, monkeypatch, style):
    """합성 모델 남측(짧은 층이 이어짐)에서 실제로 그려지는 세로 치수 글자끼리 겹치지 않는지."""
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
    opts = dict(cfg=cfg, views=["남측입면"], scale=200, north=0.0, quality="보통", formats=["png"], style=style)
    jobs.make(parts, info, opts, log=lambda *a, **k: None)
    assert seen
    for items in seen:
        cols = {}
        for a in items:
            if a[0] == "text" and a[7] == "치수" and len(a) > 8 and a[8] == 90:
                cols.setdefault(round(a[1], 2), []).append(a)
        assert cols, "세로 치수 글자가 없음"
        assert max(len(v) for v in cols.values()) >= 5, "층별 치수가 기대보다 적음"
        for v in cols.values():
            assert not _overlaps([a[2] for a in v], [draw.text_len(a[3], a[4]) for a in v], 0.5), \
                [(a[3], round(a[2], 1)) for a in v]
