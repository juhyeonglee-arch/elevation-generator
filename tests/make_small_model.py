"""시험용 '작게 저장' 모델: 렌더 메시 없이 Brep·Extrusion만 들어 있는 작은 건물.

python tests/make_small_model.py 출력.3dm

rhino3dm으로 만든 Brep·Extrusion은 렌더 메시가 없어서, 라이노에서 '작게 저장(Save Small)'한
파일과 같은 상태가 된다.
- 남쪽 벽: 창 6개가 뚫린 벽(창 테두리를 구멍으로 가진 Extrusion)
- 동·서·북 벽, 바닥·지붕 슬래브: 상자 Brep
- 원기둥 계단실: 원기둥 Brep(곡면)
단위는 mm.
"""
import sys

import rhino3dm as r

MM = 1000.0


def P(x, y, z):
    return r.Point3d(x * MM, y * MM, z * MM)


def rect_xy(x0, y0, x1, y1):
    return r.Polyline([P(x0, y0, 0), P(x1, y0, 0), P(x1, y1, 0), P(x0, y1, 0), P(x0, y0, 0)]).ToNurbsCurve()


def bbox(x0, y0, z0, x1, y1, z1):
    return r.Brep.CreateFromBoundingBox(r.BoundingBox(x0 * MM, y0 * MM, z0 * MM, x1 * MM, y1 * MM, z1 * MM))


WIN = [(x, z) for z in (1.0, 4.6) for x in (1.2, 4.6, 8.0)]  # 창 왼쪽 아래(폭 2.2, 높이 1.8)


def main(out):
    f = r.File3dm()
    f.Settings.ModelUnitSystem = r.UnitSystem.Millimeters

    def layer(name, rgb):
        L = r.Layer()
        L.Name = name
        L.Color = (*rgb, 255)
        return f.Layers.Add(L)
    lay = {"wall": layer("concrete wall", (140, 140, 140)),
           "slab": layer("concrete slab", (160, 160, 160)),
           "core": layer("metal stair core", (90, 90, 90))}

    def attr(key):
        a = r.ObjectAttributes()
        a.LayerIndex = lay[key]
        return a

    W, D, H = 11.4, 8.0, 7.2
    # 남쪽 벽(y=0 ~ -0.3): 바닥(xy)에 벽 윤곽을 그려 0.3 m 밀고, 창은 안쪽 윤곽(구멍).
    # 안쪽 윤곽은 윤곽 평면 좌표로 넣어야 해서 바닥에서 만든 뒤 x축으로 90° 세운다.
    wall = r.Extrusion.Create(rect_xy(0, 0, W, H), 0.3 * MM, True)
    for x, z in WIN:
        assert wall.AddInnerProfile(rect_xy(x, z, x + 2.2, z + 1.8)), "창 구멍 넣기 실패"
    wall.Transform(r.Transform.Rotation(3.141592653589793 / 2, r.Vector3d(1, 0, 0), r.Point3d(0, 0, 0)))
    f.Objects.AddExtrusion(wall, attr("wall"))
    for b in (bbox(0, 0, 0, 0.3, D, H), bbox(W - 0.3, 0, 0, W, D, H), bbox(0, D - 0.3, 0, W, D, H)):
        f.Objects.AddBrep(b, attr("wall"))
    for z in (0.0, 3.6, H):
        f.Objects.AddBrep(bbox(-0.3, -0.6, z - 0.25, W + 0.3, D + 0.3, z), attr("slab"))
    cyl = r.Brep.CreateFromCylinder(r.Cylinder(r.Circle(P(W + 2.0, 3.0, 0), 1.6 * MM), (H + 1.5) * MM), True, True)
    f.Objects.AddBrep(cyl, attr("core"))
    if not f.Write(out, 7):
        raise SystemExit("저장 실패")
    print("작게 저장 시험 모델:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small_model.3dm")
