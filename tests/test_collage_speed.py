"""콜라주 합성 속도 개선: 나무 그림은 한 번만 읽고, 재료별 색 입히기는 번호로 고른다."""
from conftest import ROOT  # noqa: F401  (경로 설정)


def test_tree_images_cached():
    from elevation_ai import entourage
    a = entourage.tree_images()
    b = entourage.tree_images()
    assert a and len(a) == len(b)
    assert all(x is y for x, y in zip(a, b)), "두 번째 부를 때 다시 읽음"
    a.pop()  # 돌려받은 목록을 바꿔도 저장된 목록은 그대로
    assert len(entourage.tree_images()) == len(b)


def test_compose_unknown_category_uses_default(sample_model):
    """모르는 재료 이름은 '기타' 색으로(번호 표로 바꾼 뒤에도)."""
    import numpy as np
    from elevation_ai import collage, jobs, model3dm
    parts, info = model3dm.read(str(sample_model), log=lambda *a, **k: None)
    cfg, _ = jobs.load_cfg(info)
    opts = dict(cfg=cfg, views=["남측입면"], scale=200, north=0.0, quality="보통", formats=["png"], style="collage")
    seen = []
    orig = collage.compose

    def spy(r, *a, **k):
        r["buf"]["cat"] = ["이상한재료" if c == "벽돌" else c for c in r["buf"]["cat"]]
        res = orig(r, *a, **k)
        seen.append((dict(r["buf"]), res))
        return res
    collage.compose = spy
    try:
        jobs.make(parts, info, opts, log=lambda *a, **k: None)
    finally:
        collage.compose = orig
    B, res = seen[0]
    odd = [i for i, c in enumerate(B["cat"]) if c == "이상한재료"]
    assert odd
    m = np.isin(B["part"], odd)
    assert m.any()
    assert (res["base"][..., 3][m] == 255).all()
