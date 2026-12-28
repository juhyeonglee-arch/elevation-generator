"""콜라주 PNG·PDF: 땅 띠가 건물 그림·선 위, 점경 아래에 그려져 지형 단면 아래 건물 밑동을 가리는지."""
from conftest import ROOT  # noqa: F401  (경로 설정)


def test_collage_earth_band_above_buildings_below_sprites():
    import matplotlib.pyplot as plt
    from elevation_ai import draw
    fig, ax = plt.subplots()
    draw._mpl_prim(ax, ("poly", [(0, 0), (10, 0), (10, -5), (0, -5)], "earth-collage", "지반"), 0, 0, 1)
    z = ax.patches[-1].get_zorder()
    plt.close(fig)
    base_z, line_z_max, sprite_z = 1, 3 + 5 * 0.1, 4  # collage.draw_collage 의 순서
    assert line_z_max < z < sprite_z, z
    assert z > base_z
