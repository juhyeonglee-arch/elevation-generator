"""PDF 글꼴 넣기 속도 개선(draw._speed_up_pdf_fonts)이 켜져 있고, 결과 글꼴이 원래와 같은지."""
from conftest import ROOT  # noqa: F401  (경로 설정)


def _outline(font, name):
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    pen = DecomposingRecordingPen(font.getGlyphSet())
    font.getGlyphSet()[name].draw(pen)
    return pen.value


def test_pdf_font_subset_uses_lite_copy(tmp_path):
    from elevation_ai import draw  # noqa: F401  (불러오면 바뀐 함수가 걸린다)
    import matplotlib.pyplot as plt
    from matplotlib.backends import _backend_pdf_ps as pdfps
    from fontTools.ttLib import TTFont

    assert hasattr(pdfps.get_glyphs_subset, "_elev_orig"), "PDF 글꼴 속도 개선이 안 걸림"

    fig = plt.figure(figsize=(2, 1))
    fig.text(0.1, 0.5, "남측입면 1:200 RF +16,500", fontsize=8)
    fig.text(0.1, 0.2, "재료 표", fontsize=8, weight="semibold")
    out = tmp_path / "t.pdf"
    fig.savefig(out)
    plt.close(fig)
    data = out.read_bytes()
    assert b"/FontFile2" in data and b"Pretendard" in data, "PDF에 글꼴이 안 들어감"

    # 표를 뺀 사본으로 만든 부분 글꼴과 원래 글꼴로 만든 부분 글꼴의 글자 모양이 같아야 한다
    path = str(ROOT / "elevation_ai" / "fonts" / "Pretendard-Regular.ttf")
    from matplotlib.font_manager import FontPath
    gids = set(range(500, 620))
    with pdfps.get_glyphs_subset(FontPath(path, 0), gids) as a, \
            pdfps.get_glyphs_subset._elev_orig(FontPath(path, 0), gids) as b:
        fa, fb = a.font, b.font
        assert "GSUB" not in fa and "GPOS" not in fa
        # 원래 글꼴 쪽은 GSUB로 이어지는 글리프가 더 들어갈 수 있어 번호가 다를 수 있다 → 요청한 글리프끼리 비교
        oa, ob = fa.getGlyphOrder(), fb.getGlyphOrder()
        for gid in gids:
            na, nb = oa[a.glyph_index_map[gid]], ob[b.glyph_index_map[gid]]
            assert na == nb, gid
            assert _outline(fa, na) == _outline(fb, nb), na
            assert fa["hmtx"][na] == fb["hmtx"][nb], na
