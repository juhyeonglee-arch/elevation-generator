"""렌더 메시가 없는 Brep·Extrusion(라이노 '작게 저장' 등)을 직접 삼각형으로 나눈다.

rhino3dm에는 Brep을 메시로 바꾸는 기능이 없어서, 면마다 다음처럼 근사한다.
- 평면인 면: 테두리(바깥 고리 + 구멍 고리)의 모서리 곡선을 점으로 따라가 다각형을 만들고,
  구멍을 바깥 고리에 이어 붙인 뒤 귀 자르기(ear clipping)로 삼각형을 만든다. 창 구멍도 그대로 남는다.
- 곡면: 밑바탕 곡면을 격자로 찍어 삼각형을 만든다(잘라낸 부분은 무시 → 구멍은 메워질 수 있음).
입면도는 멀리서 본 그림이라 이 정도 근사로 충분하다.
"""
import numpy as np

EDGE_SEG = 24     # 곡선 모서리 한 개를 나누는 최대 조각 수
GRID_MAX = 24     # 곡면 격자 한 방향 최대 칸 수


def _edge_points(edge):
    """모서리 곡선 → 점 목록(양 끝 포함)."""
    d = edge.Domain
    a, b = d.T0, d.T1
    if not edge.IsLinear(1e-6):
        try:
            if edge.IsPolyline():
                pl = edge.TryGetPolyline()
                pts = [(pl[i].X, pl[i].Y, pl[i].Z) for i in range(len(pl))]
                if len(pts) >= 2:
                    return pts
        except Exception:
            pass
    n = 1 if edge.IsLinear(1e-6) else EDGE_SEG
    pts = []
    for i in range(n + 1):
        p = edge.PointAt(a + (b - a) * i / n)
        pts.append((p.X, p.Y, p.Z))
    return pts


def _loop_polygon(brep, loop, cache):
    """고리의 모서리들을 끝점끼리 맞춰 이어서 닫힌 점 목록을 만든다(방향 표시에 기대지 않음)."""
    chunks = []
    for k in range(loop.TrimCount):
        ei = loop.Trims[k].EdgeIndex
        if ei < 0:
            continue  # 특이점(꼭짓점으로 줄어든 테두리)
        if ei not in cache:
            cache[ei] = _edge_points(brep.Edges[ei])
        chunks.append(cache[ei])
    if not chunks:
        return None
    if len(chunks) == 1:
        pts = list(chunks[0])
    else:
        # 첫 조각 방향: 다음 조각과 맞닿는 쪽이 끝이 되게
        first, nxt = chunks[0], chunks[1]
        d_end = min(_d2(first[-1], nxt[0]), _d2(first[-1], nxt[-1]))
        d_start = min(_d2(first[0], nxt[0]), _d2(first[0], nxt[-1]))
        pts = list(first if d_end <= d_start else first[::-1])
        for c in chunks[1:]:
            if _d2(pts[-1], c[0]) <= _d2(pts[-1], c[-1]):
                pts += c[1:]
            else:
                pts += c[::-1][1:]
    if len(pts) > 1 and _d2(pts[0], pts[-1]) < 1e-12 * (1 + _d2(pts[0], (0, 0, 0))):
        pts = pts[:-1]
    # 겹친 점 빼기
    out = [pts[0]]
    for p in pts[1:]:
        if _d2(p, out[-1]) > 1e-18:
            out.append(p)
    return out if len(out) >= 3 else None


def _d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def _area2(poly):
    s = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i - 1]; x1, y1 = poly[i]
        s += x0 * y1 - x1 * y0
    return s


def _seg_cross(p, q, a, b):
    """선분 pq와 ab가 (끝점 공유를 빼고) 서로 엇갈리는지."""
    def o(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    d1, d2, d3, d4 = o(p, q, a), o(p, q, b), o(a, b, p), o(a, b, q)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0) and d1 * d2 < 0 and d3 * d4 < 0


def _bridge(outer, hole, oidx, hidx):
    """구멍을 바깥 고리에 잇는다: 구멍의 x가 가장 큰 점에서 보이는 바깥 점으로 다리를 놓는다."""
    hi = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
    h = hole[hi]
    edges = [(outer[i - 1], outer[i]) for i in range(len(outer))] + [(hole[i - 1], hole[i]) for i in range(len(hole))]
    cand = sorted(range(len(outer)), key=lambda i: _d2((*outer[i], 0), (*h, 0)))
    best = cand[0]
    for i in cand:
        o = outer[i]
        if all(not _seg_cross(h, o, a, b) for a, b in edges):
            best = i
            break
    ring = hole[hi:] + hole[:hi + 1]
    ridx = hidx[hi:] + hidx[:hi + 1]
    new = outer[:best + 1] + ring + outer[best:]
    nidx = oidx[:best + 1] + ridx + oidx[best:]
    return new, nidx


def _in_tri(p, a, b, c):
    def s(u, v, w):
        return (u[0] - w[0]) * (v[1] - w[1]) - (v[0] - w[0]) * (u[1] - w[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    neg = d1 < 0 or d2 < 0 or d3 < 0
    pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (neg and pos)


def triangulate(outer, holes=()):
    """2D 다각형(바깥 + 구멍들) → 삼각형 목록 [(i, j, k)]. 번호는 outer 다음에 holes를 이어 붙인 순서."""
    outer = [tuple(p) for p in outer]
    if _area2(outer) < 0:
        oidx = list(range(len(outer)))[::-1]; outer = outer[::-1]
    else:
        oidx = list(range(len(outer)))
    base = len(outer)
    hl = []
    for h in holes:
        h = [tuple(p) for p in h]
        idx = list(range(base, base + len(h)))
        base += len(h)
        if _area2(h) > 0:  # 구멍은 반대 방향(시계 방향)
            h = h[::-1]; idx = idx[::-1]
        hl.append((h, idx))
    # x가 큰 구멍부터 잇는다
    hl.sort(key=lambda t: -max(p[0] for p in t[0]))
    poly, pidx = outer, oidx
    for h, idx in hl:
        poly, pidx = _bridge(poly, h, pidx, idx)
    # 귀 자르기
    tris = []
    V = list(range(len(poly)))
    guard = 0
    while len(V) > 3 and guard < 10 * len(poly) ** 2 + 100:
        guard += 1
        n = len(V)
        cut = False
        for i in range(n):
            a, b, c = V[i - 1], V[i], V[(i + 1) % n]
            pa, pb, pc = poly[a], poly[b], poly[c]
            cr = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if cr <= 1e-14:
                continue
            ok = True
            for j in V:
                if j in (a, b, c):
                    continue
                pj = poly[j]
                if pj in (pa, pb, pc):
                    continue  # 다리로 생긴 같은 자리 점
                if _in_tri(pj, pa, pb, pc):
                    ok = False
                    break
            if ok:
                tris.append((pidx[a], pidx[b], pidx[c]))
                del V[i]
                cut = True
                break
        if not cut:  # 퇴화(일직선 점 등): 하나 버리고 계속
            del V[0]
    if len(V) == 3:
        a, b, c = V
        tris.append((pidx[a], pidx[b], pidx[c]))
    return tris


def _planar_face(brep, face, cache):
    loops = []
    for li in range(len(face.Loops)):
        L = face.Loops[li]
        pts = _loop_polygon(brep, L, cache)
        if pts:
            loops.append((str(L.LoopType).endswith("Outer"), pts))
    if not loops:
        return None
    outer = next((p for o, p in loops if o), loops[0][1])
    holes = [p for o, p in loops if p is not outer]
    allp = np.array(outer + [q for h in holes for q in h], float)
    # 평면 좌표계(Newell 법선)
    P = np.array(outer, float)
    nrm = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i - 1], P[i]
        nrm += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    if np.linalg.norm(nrm) < 1e-15:
        return None
    nrm /= np.linalg.norm(nrm)
    ax = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, ax); u /= np.linalg.norm(u); v = np.cross(nrm, u)
    o = allp[0]
    uv = np.c_[(allp - o) @ u, (allp - o) @ v]
    n0 = len(outer)
    hs, k = [], n0
    for h in holes:
        hs.append(uv[k:k + len(h)].tolist()); k += len(h)
    tris = triangulate(uv[:n0].tolist(), hs)
    if not tris:
        return None
    return allp, np.array(tris, int)


def _grid_face(face):
    d0, d1 = face.Domain(0), face.Domain(1)
    try:
        s0, s1 = face.SpanCount(0), face.SpanCount(1)
    except Exception:
        s0 = s1 = 1
    nu = max(2, min(GRID_MAX, s0 * 4))
    nv = max(2, min(GRID_MAX, s1 * 4))
    # 직선 방향(원기둥 높이 등)은 1칸이면 충분
    try:
        if face.IsoCurve(1, d0.T0 * 0.5 + d0.T1 * 0.5).IsLinear(1e-6):
            nv = 1
        if face.IsoCurve(0, d1.T0 * 0.5 + d1.T1 * 0.5).IsLinear(1e-6):
            nu = 1
    except Exception:
        pass
    us = [d0.T0 + (d0.T1 - d0.T0) * i / nu for i in range(nu + 1)]
    vs = [d1.T0 + (d1.T1 - d1.T0) * j / nv for j in range(nv + 1)]
    V = []
    for vv in vs:
        for uu in us:
            p = face.PointAt(uu, vv)
            V.append((p.X, p.Y, p.Z))
    F = []
    w = nu + 1
    for j in range(nv):
        for i in range(nu):
            a = j * w + i
            F.append((a, a + 1, a + w + 1)); F.append((a, a + w + 1, a + w))
    V = np.array(V, float)
    if not np.isfinite(V).all():
        return None
    return V, np.array(F, int)


def brep_meshes(brep, faces=None):
    """메시 없는 Brep → [(V, F)] 면마다 하나. 실패한 면은 건너뛴다. (결과, 곡면 근사 면 수)
    faces: 나눌 면 번호 목록(없으면 전부)."""
    out, curved = [], 0
    cache = {}
    for fi in (range(len(brep.Faces)) if faces is None else faces):
        f = brep.Faces[fi]
        try:
            if f.IsPlanar(1e-6):
                a = _planar_face(brep, f, cache)
            else:
                a = _grid_face(f); curved += 1
        except Exception:
            a = None
        if a is not None:
            out.append(a)
    return out, curved

