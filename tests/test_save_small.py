"""'작게 저장'(렌더 메시 없음) 모델: Brep·Extrusion을 프로그램이 직접 면으로 나눠 읽는지."""
import numpy as np
import pytest

from conftest import ROOT  # noqa: F401  (경로 설정)


def _area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()


def test_triangulate_polygon_with_holes():
    from elevation_ai.tess import triangulate
    outer = [(0, 0), (10, 0), (10, 6), (0, 6)]
    holes = [[(1, 1), (3, 1), (3, 3), (1, 3)], [(6, 2), (6, 5), (9, 5), (9, 2)]]  # 방향이 서로 달라도 됨
    tris = triangulate(outer, holes)
    P = np.array(outer + holes[0] + holes[1], float)
    V = np.c_[P, np.zeros(len(P))]
    assert _area(V, np.array(tris)) == pytest.approx(60 - 4 - 9)


def test_triangulate_concave():
    from elevation_ai.tess import triangulate
    L = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]  # ㄴ자
    P = np.c_[np.array(L, float), np.zeros(len(L))]
    assert _area(P, np.array(triangulate(L))) == pytest.approx(7)


@pytest.fixture(scope="module")
def small_model(tmp_path_factory):
    import make_small_model
    p = tmp_path_factory.mktemp("small") / "small_site.3dm"
    make_small_model.main(str(p))
    return p


def test_read_save_small_model(small_model):
    from elevation_ai import model3dm
    parts, info = model3dm.read(str(small_model), log=lambda *a, **k: None)
    assert parts, "메시 없는 모델에서 아무것도 못 읽음"
    assert any("직접 면을 나눠" in w for w in info["warnings"])
    assert not any("빠졌어요" in w for w in info["warnings"])
    names = {p[2] for p in parts}
    assert {"concrete wall", "concrete slab", "metal stair core"} <= names
    # 남쪽 벽 앞면(y=-300 mm 평면): 11.4 x 7.2 m 에서 창 6개(2.2 x 1.8 m)를 뺀 넓이
    front = sum(_area(V, F) for V, F, n, _ in parts
                if n == "concrete wall" and np.allclose(V[:, 1], -0.3, atol=1e-6))
    assert front == pytest.approx(11.4 * 7.2 - 6 * 2.2 * 1.8, rel=1e-6)
    # 원기둥 옆면 근사 넓이(2πrh)
    core = sum(_area(V, F) for V, F, n, _ in parts if n == "metal stair core")
    assert core == pytest.approx(2 * np.pi * 1.6 * 8.7 + 2 * np.pi * 1.6 ** 2, rel=0.03)


def test_make_elevation_from_save_small(small_model, artifacts):
    from elevation_ai import jobs, model3dm
    from PIL import Image
    parts, info = model3dm.read(str(small_model), log=lambda *a, **k: None)
    cfg, _ = jobs.load_cfg(info)
    opts = dict(cfg=cfg, views=["남측입면"], scale=100, north=0.0, quality="보통", formats=["png"])
    out, res = jobs.make(parts, info, opts, log=lambda *a, **k: None)
    import os
    import shutil
    png = os.path.join(out, res["views"][0]["preview"])
    shutil.copy(png, artifacts / "save_small_남측입면_1-100.png")
    im = np.asarray(Image.open(png).convert("L"), dtype=np.float32)
    dark = (im < 200).mean()
    assert 0.02 < dark < 0.6, dark
