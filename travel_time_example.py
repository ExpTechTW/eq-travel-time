"""
走時表高速查詢範例 — 地震預警用
================================================================
用法概念：一次地震 = 一個 Source。建立 Source 時就把「該深度」的 P/S 走時
曲線先內插好（只做一次），之後對成千上萬個目標點 / 動畫每一影格的查詢都只是
一維內插，達到超高速。

功能
  1. Source.travel_time(目標經緯度)         -> 目標點的 P/S 走時
  2. Source.wavefront(已經過時間)           -> P/S 波前的 2D(地表) 與 3D 距離
                                              （畫預警擴散圈用）

邊界處理：一律「保證回傳」。超出表格範圍（距離 > 600 km / 時間過長 / 深度 > 300
km）時，退化為以表格邊緣視速度做的低精度線性外插（與表格邊界連續）。
依賴：無（純標準函式庫）。
"""
from __future__ import annotations
import json, math, os, bisect

_EARTH_R = 6371.0  # km


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _EARTH_R * math.asin(math.sqrt(a))


def _interp_increasing(xs, ys, x):
    """在遞增序列 xs 上把 (xs,ys) 內插到 x；邊界外夾住（給格點用）。"""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    j = bisect.bisect_right(xs, x) - 1
    f = (x - xs[j]) / (xs[j + 1] - xs[j])
    return ys[j] * (1 - f) + ys[j + 1] * f


class TravelTimeTable:
    """載入一次 time.json，之後用 .source(...) 針對單一地震建立高速查詢器。"""

    def __init__(self, path=None):
        if path is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "time.json")
        t = json.load(open(path, encoding="utf-8"))
        self.depth = t["depth"]           # 66
        self.dist = t["dist"]             # 96
        self.P = t["p"]                   # 66 x 96
        self.SP = t["sp"]                 # 66 x 96
        self.dmax = self.depth[-1]
        self.rmax = self.dist[-1]

    def source(self, epi_lat, epi_lon, depth_km):
        return Source(self, epi_lat, epi_lon, depth_km)


class Source:
    """單一地震（震央 + 深度）。建立時預先算好該深度的 P/S 走時曲線。"""

    def __init__(self, table: TravelTimeTable, epi_lat, epi_lon, depth_km):
        self.tbl = table
        self.epi_lat = epi_lat
        self.epi_lon = epi_lon
        self.depth = max(0.0, float(depth_km))
        dep = table.depth
        # 深度夾到 [0, dmax]，並在該深度把兩列 P/S 走時線性內插成一維曲線（只做一次）
        dq = min(self.depth, table.dmax)
        if dq <= dep[0]:
            i, f = 0, 0.0
        elif dq >= dep[-1]:
            i, f = len(dep) - 2, 1.0
        else:
            i = bisect.bisect_right(dep, dq) - 1
            f = (dq - dep[i]) / (dep[i + 1] - dep[i])
        P0, P1 = table.P[i], table.P[i + 1]
        S0, S1 = table.SP[i], table.SP[i + 1]
        self.pr = [P0[k] * (1 - f) + P1[k] * f for k in range(len(P0))]          # P 走時
        self.sr = [self.pr[k] + (S0[k] * (1 - f) + S1[k] * f) for k in range(len(P0))]  # S 走時
        self.dist = table.dist
        # 邊緣視速度（表格範圍外的低精度外插用；與邊界連續）
        self._vp_edge = self._edge_v(self.pr)
        self._vs_edge = self._edge_v(self.sr)

    def _edge_v(self, row):
        """表格尾端的視速度（km/s），用最後兩格點的 dR/dt，夾到合理範圍。"""
        dr = self.dist[-1] - self.dist[-2]
        dt = row[-1] - row[-2]
        v = dr / dt if dt > 0 else 8.0
        return min(max(v, 4.0), 9.0)

    # ---------- 需求 1：目標點的 P / S 走時 ----------
    def travel_time(self, tgt_lat, tgt_lon):
        epi = _haversine_km(self.epi_lat, self.epi_lon, tgt_lat, tgt_lon)
        return self.travel_time_epi(epi)

    def travel_time_epi(self, epi_km):
        epi = max(0.0, float(epi_km))
        P = self._forward(self.pr, self._vp_edge, epi)
        S = self._forward(self.sr, self._vs_edge, epi)
        return {"P": round(P, 3), "S": round(S, 3), "SP": round(S - P, 3),
                "epi_km": round(epi, 3), "hypo_km": round(math.hypot(epi, self.depth), 3)}

    def _forward(self, row, v_edge, epi):
        """震央距 -> 走時；超出表尾用邊緣視速度線性外插（保證回傳）。"""
        if epi <= self.dist[-1]:
            return _interp_increasing(self.dist, row, epi)
        return row[-1] + (epi - self.dist[-1]) / v_edge

    # ---------- 需求 2：波前的 2D / 3D 距離 ----------
    def wavefront(self, elapsed_s):
        t = max(0.0, float(elapsed_s))
        rP = self._invert(self.pr, self._vp_edge, t)
        rS = self._invert(self.sr, self._vs_edge, t)
        return {
            "P": {"r2d": round(rP, 3), "r3d": round(self._r3d(self.pr, rP, t), 3)},
            "S": {"r2d": round(rS, 3), "r3d": round(self._r3d(self.sr, rS, t), 3)},
        }

    def _r3d(self, row, r2d, t):
        """波前 3D(震源直線)距離。已到地表用斜距；未到地表則由 0 線性升到 depth。"""
        if r2d > 0.0:
            return math.hypot(r2d, self.depth)     # 已抵地表：震源到地表波前的斜距
        vt = row[0]                                # R=0 的垂直走時
        if vt <= 0.0:
            return 0.0                             # 地表震源
        return min(t, vt) / vt * self.depth        # 尚在向上傳播：0 -> depth

    def _invert(self, row, v_edge, t):
        """走時 t -> 震央距（波前地表半徑）；保證回傳。"""
        if t <= row[0]:
            return 0.0                              # 尚未到達地表 -> 半徑 0
        if t >= row[-1]:
            return self.dist[-1] + (t - row[-1]) * v_edge   # 超出表尾 -> 外插
        j = bisect.bisect_right(row, t) - 1         # row 遞增
        f = (t - row[j]) / (row[j + 1] - row[j])
        return self.dist[j] * (1 - f) + self.dist[j + 1] * f


if __name__ == "__main__":
    import time
    tbl = TravelTimeTable()
    # 2024/04/03 花蓮地震：震央約 (23.77N, 121.67E)、深度 ~30 km
    src = tbl.source(epi_lat=23.77, epi_lon=121.67, depth_km=30)

    print("== 需求1：各目標點 P/S 走時 ==")
    for name, la, lo in [("臺北", 25.03, 121.56), ("臺中", 24.15, 120.67),
                         ("高雄", 22.62, 120.31), ("宜蘭", 24.76, 121.75)]:
        r = src.travel_time(la, lo)
        print(f"  {name}: 震央距 {r['epi_km']:6.1f}km 震源距 {r['hypo_km']:6.1f}km "
              f"-> P {r['P']:6.2f}s  S {r['S']:6.2f}s  (S-P {r['SP']:.2f}s)")

    print("\n== 需求2：波前 2D(地表)/3D 距離 ==")
    for t in [5, 10, 20, 40, 80]:
        w = src.wavefront(t)
        print(f"  t={t:3d}s: P 2D {w['P']['r2d']:6.1f}km 3D {w['P']['r3d']:6.1f}km | "
              f"S 2D {w['S']['r2d']:6.1f}km 3D {w['S']['r3d']:6.1f}km")

    print("\n== 邊界情況（保證回傳，超範圍走低精度外插）==")
    print("  極遠目標 epi=1500km:", src.travel_time_epi(1500))
    print("  超長時間 t=300s 波前:", src.wavefront(300))
    print("  t=0 波前:", src.wavefront(0))

    print("\n== 速度 ==")
    N = 500000
    t0 = time.perf_counter()
    for k in range(N):
        src.travel_time_epi(50.0 + (k % 500))
    dt = (time.perf_counter() - t0) / N * 1e6
    print(f"  travel_time_epi: {dt:.3f} us/次  ({1e6/dt:,.0f} 次/秒)")
