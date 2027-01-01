"""콜라주 그림 층은 투명한 바깥을 잘라 넘긴다: 같은 자리에 같은 크기로 놓이는지."""
import numpy as np


def test_alpha_box_pads_and_clips():
    from elevation_ai.collage import alpha_box
    a = np.zeros((50, 80), np.uint8)
    assert alpha_box(a) is None
    a[10:20, 30:41] = 255
    assert alpha_box(a, pad=2) == (8, 22, 28, 43)
    a[0, 0] = 1
    assert alpha_box(a, pad=2) == (0, 22, 0, 43)


def test_crop_keeps_position():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from elevation_ai.collage import _imshow_crop
    img = np.zeros((100, 200, 4), np.uint8)
    img[40:60, 50:70] = (200, 30, 30, 255)
    ext = (10.0, 30.0, 5.0, 15.0)  # 가로 0.1, 세로 0.1 단위/픽셀
    fig, ax = plt.subplots()
    _imshow_crop(ax, img, ext, zorder=1)
    im, = ax.get_images()
    assert im.get_array().shape[:2] == (24, 24)
    l, r, b, t = im.get_extent()
    assert np.allclose([l, r, b, t], [10 + 48 * 0.1, 10 + 72 * 0.1, 15 - 62 * 0.1, 15 - 38 * 0.1])
    _imshow_crop(ax, np.zeros((10, 10, 4), np.uint8), ext, zorder=2)  # 전부 투명 → 안 그림
    assert len(ax.get_images()) == 1
    plt.close(fig)
