"""레이어·재질 이름 → 재료 자동 분류 시험.

틀리기 쉬운 이름을 표로 모아 둔다. 새로 틀린 이름을 찾으면 여기에 한 줄 더한다."""
import pytest

from elevation_ai.elevation import classify

CASES = [
    # 시험 모델 레이어(바뀌면 기준 그림도 바뀐다)
    ("A_concrete slab", "콘크리트"), ("A_concrete wall", "콘크리트"), ("A_glass", "유리"),
    ("A_metal frame", "금속"), ("B_brick wall", "벽돌"), ("B_window glass", "유리"),
    ("B_wood louver", "목재"), ("나무", "수목"), ("주변 건물", "기타"), ("지형", "기타"),
    # 낱말 일부만 맞아서 틀리던 이름(v0.9)
    ("Curtain wall", "유리"),        # wall이 먼저 걸려 콘크리트였음
    ("CurtainWall", "유리"),
    ("창고", "기타"),                # '창'이 걸려 유리였음
    ("Polysurface", "기타"),         # poly가 걸려 폴리카보네이트였음
    ("Arch_mass", "기타"),           # rc 글자가 걸려 콘크리트였음
    # 부재 이름만 있을 때(v0.9에서는 기타)
    ("외벽 패널", "금속"), ("Louver", "금속"), ("Roof", "콘크리트"), ("지붕", "콘크리트"),
    ("계단", "콘크리트"), ("Stair", "콘크리트"), ("Windows", "유리"),
    # 재료 이름이 부재 이름보다 앞선다
    ("목재 루버", "목재"), ("징크 지붕", "금속"), ("난간 유리", "유리"), ("창호 프레임", "금속"),
    ("RC벽", "콘크리트"), ("Polycarbonate panel", "폴리카보네이트"), ("PC block wall", "콘크리트블록"),
    ("Layer 03", "기타"), ("Door", "기타"),
]


@pytest.mark.parametrize("name,want", CASES)
def test_classify_layer_name(name, want):
    assert classify(name, "") == want


def test_classify_uses_material_name():
    """레이어 이름이 애매하면 라이노 재질 이름으로 맞힌다."""
    assert classify("Layer 03", "Glass_Clear") == "유리"
    assert classify("Layer 05", "Exposed Concrete") == "콘크리트"
