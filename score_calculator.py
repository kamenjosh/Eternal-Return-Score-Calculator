"""
토너먼트 게임 점수 자동 집계 스크립트
--------------------------------------
사용법:
  python score_calculator.py <csv파일1> [csv파일2] ...

출력:
  - 콘솔: 팀명 병합 내역 + 라운드별 상세 + 누적 점수표
  - tournament_scores.csv: 최종 합산 점수표
  - round_<N>_scores.png / final_scores.png
"""

import sys, os, re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
from difflib import SequenceMatcher
from pathlib import Path

# ── 한국어 폰트 ──────────────────────────────────────────────
def _find_font():
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc",
              "C:/Windows/Fonts/malgun.ttf"]:
        if os.path.exists(p):
            matplotlib.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
            return p
    return None

FONT_PATH = _find_font()
matplotlib.rcParams["axes.unicode_minus"] = False
def _fp(): return fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None

# ── 설정 ─────────────────────────────────────────────────────
RANK_SCORE_TABLE     = {1:10, 2:7, 3:5, 4:4, 5:3, 6:2, 7:1, 8:0}
TEAM_MERGE_THRESHOLD = 0.85   # 이 유사도 이상이면 같은 팀으로 병합
DIVIDER              = "=" * 72

# ── PNG 색상 ─────────────────────────────────────────────────
MEDAL  = {1:"#FFD700", 2:"#C0C0C0", 3:"#CD7F32"}
BG     = "#0D1117"; PANEL="#161B22"; TEXT="#E6EDF3"
ACCENT = "#58A6FF"; SUB  ="#8B949E"; BAR_DEF="#4A90D9"


# ═════════════════════════════════════════════════════════════
# 팀명 정규화 & 병합
# ═════════════════════════════════════════════════════════════

def normalize(name: str) -> str:
    return re.sub(r"\s+", "", name).lower()

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def build_canonical_map(all_names: list[str]) -> dict[str, str]:
    """
    전체 라운드 팀명을 받아 유사한 이름끼리 묶고,
    각 그룹에서 '가장 먼저 등장한 이름'을 대표로 채택하는 매핑을 반환합니다.
    """
    teams = list(dict.fromkeys(all_names))   # 등장 순서 유지 중복 제거
    parent = {t: t for t in teams}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            # 먼저 등장한 쪽을 대표로
            if teams.index(ra) <= teams.index(rb): parent[rb] = ra
            else:                                   parent[ra] = rb

    for i in range(len(teams)):
        for j in range(i+1, len(teams)):
            if similarity(teams[i], teams[j]) >= TEAM_MERGE_THRESHOLD:
                union(teams[i], teams[j])

    return {t: find(t) for t in teams}


# ═════════════════════════════════════════════════════════════
# CSV 처리
# ═════════════════════════════════════════════════════════════

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["teamName"] = df["teamName"].str.strip()
    return df

def apply_canonical(df: pd.DataFrame, cmap: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["teamName_original"] = df["teamName"]
    df["teamName"] = df["teamName"].map(lambda n: cmap.get(n, n))
    return df

def validate_csv(df: pd.DataFrame) -> list[str]:
    warnings = []
    required = ["rank","teamName","gameId",
                "tournament kill score","tournament rank score","tournament total score"]
    miss = [c for c in required if c not in df.columns]
    if miss: return [f"[오류] 필수 컬럼 누락: {miss}"]

    grp = df.groupby("teamName")[["rank","gameId",
          "tournament kill score","tournament rank score","tournament total score"]].nunique()
    for team, row in grp.iterrows():
        if row["rank"] > 1:                         warnings.append(f"[경고] '{team}' rank가 플레이어마다 다릅니다")
        if row["gameId"] > 1:                       warnings.append(f"[경고] '{team}' gameId가 여러 개입니다")
        if row["tournament kill score"] > 1:        warnings.append(f"[경고] '{team}' kill score 불일치")
        if row["tournament rank score"] > 1:        warnings.append(f"[경고] '{team}' rank score 불일치")
        if row["tournament total score"] > 1:       warnings.append(f"[경고] '{team}' total score 불일치")

    sm = df.groupby("teamName")[["rank","tournament kill score",
                                  "tournament rank score","tournament total score"]].first().reset_index()
    for _, r in sm.iterrows():
        rank = int(r["rank"]); ers = RANK_SCORE_TABLE.get(rank, 0)
        exp  = ers + r["tournament kill score"]
        if r["tournament rank score"] != ers:
            warnings.append(f"[경고] '{r['teamName']}' 순위점수 불일치 (파일:{r['tournament rank score']} / 기대:{ers})")
        if abs(r["tournament total score"] - exp) > 0.01:
            warnings.append(f"[경고] '{r['teamName']}' total score 불일치 (파일:{r['tournament total score']} / 재계산:{exp:.1f})")

    for rv, cnt in sm["rank"].value_counts().items():
        if cnt > 1:
            warnings.append(f"[경고] {rv}위 팀이 {cnt}개: {sm[sm['rank']==rv]['teamName'].tolist()}")

    return warnings

def extract_summary(df: pd.DataFrame) -> pd.DataFrame:
    sm = df.groupby("teamName")[["rank","gameId",
         "tournament kill score","tournament rank score","tournament total score"]].first().reset_index()
    sm.columns = ["teamName","rank","gameId","kill_score","rank_score","total_score"]
    return sm


# ═════════════════════════════════════════════════════════════
# 콘솔 출력
# ═════════════════════════════════════════════════════════════

def print_round_detail(sm: pd.DataFrame, rnum: int, label: str):
    print(f"\n{'━'*72}\n  라운드 {rnum}  |  {label}\n{'━'*72}")
    print(f"  {'팀명':<26} {'순위':>4}  {'순위점수':>8}  {'킬점수':>8}  {'합계':>8}  검증")
    print(f"  {'-'*66}")
    for _, r in sm.sort_values("rank").iterrows():
        rank = int(r["rank"]); ers = RANK_SCORE_TABLE.get(rank, 0)
        tot  = ers + r["kill_score"]
        chk  = "✓" if abs(tot - r["total_score"]) < 0.01 else f"✗(파일:{r['total_score']})"
        print(f"  {r['teamName']:<26} {rank:>4}위  {r['rank_score']:>8.1f}  {r['kill_score']:>8.1f}  {tot:>8.1f}  {chk}")
    print()

def print_cumulative(cum: dict[str, float], rnum: int):
    print(f"  ┌─ 누적 점수 ({rnum}라운드 반영, 총 {len(cum)}팀) ────────────────┐")
    print(f"  {'순위':>4}  {'팀명':<26} {'누적 점수':>10}\n  {'─'*46}")
    for i,(t,s) in enumerate(sorted(cum.items(), key=lambda x:-x[1]), 1):
        print(f"  {i:>4}위  {t:<26} {s:>10.1f}")
    print()


# ═════════════════════════════════════════════════════════════
# PNG 생성
# ═════════════════════════════════════════════════════════════

def save_png(ranking: list[tuple[str,float]], title: str, subtitle: str,
             out: str, details: list[dict] | None = None):

    has_d  = details is not None and len(details) > 0
    d_rows = sum(len(d["rows"]) for d in details) if has_d else 0
    d_blks = len(details) if has_d else 0
    fh     = 3.2 + len(ranking)*0.52 + (d_blks*1.2 + d_rows*0.38 if has_d else 0)
    fig    = plt.figure(figsize=(11, fh), facecolor=BG)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.97, bottom=0.03)
    yc = fh - 0.5

    def yf(y): return y / fh
    def tx(text, xf, yi, sz, color=TEXT, ha="left", w="normal", a=1.0):
        fig.text(xf, yf(yi), text, fontsize=sz, color=color, ha=ha, va="center",
                 fontweight=w, alpha=a, fontproperties=_fp())
    def rect(xf, yi, wf, hi, color, alpha=0.7):
        ax = fig.add_axes([xf, yf(yi-hi/2), wf, hi/fh], zorder=0)
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0.01,0.05),0.98,0.90,
            boxstyle="round,pad=0,rounding_size=0.02",
            facecolor=color, edgecolor="none", alpha=alpha, transform=ax.transAxes))
    def hline(yi, c=ACCENT, h=0.002):
        ax = fig.add_axes([0.04, yf(yi), 0.92, h]); ax.set_facecolor(c); ax.set_axis_off()

    # 헤더
    yc -= 0.1;  tx(title,    0.5, yc, 26, ACCENT, "center", "bold")
    yc -= 0.45; tx(subtitle, 0.5, yc, 12, SUB,   "center")
    yc -= 0.45; hline(yc); yc -= 0.35

    # 컬럼 헤더
    CR,CT,CS,CB = 0.06,0.15,0.76,0.82
    tx("순위",CR,yc,10,SUB,"center"); tx("팀명",CT,yc,10,SUB); tx("총점",CS,yc,10,SUB,"right")
    yc -= 0.1; hline(yc, PANEL, 0.0015); yc -= 0.28

    ms = max(s for _,s in ranking) if ranking else 1
    for i,(team,score) in enumerate(ranking):
        pl = i+1; rh = 0.46
        rect(0.04, yc, 0.92, rh*0.88, "#1C2330" if i%2==0 else PANEL)
        lbl = {1:"1위 ★",2:"2위 ★",3:"3위 ★"}.get(pl, f"{pl}위")
        tx(lbl,  CR, yc, 13 if pl<=3 else 11, MEDAL.get(pl,SUB), "center","bold")
        tx(team, CT, yc, 12, MEDAL.get(pl,TEXT) if pl<=3 else TEXT, w="bold" if pl<=3 else "normal")
        tx(f"{score:.1f}", CS, yc, 13, MEDAL.get(pl,ACCENT), "right","bold")
        bf = max(score/ms*0.14, 0.002)
        ax = fig.add_axes([CB, yf(yc)-0.018, bf, 0.032])
        ax.barh([0],[1],color=MEDAL.get(pl,BAR_DEF),alpha=0.85,height=0.7); ax.set_axis_off()
        yc -= rh

    yc -= 0.2
    if has_d:
        hline(yc); yc -= 0.45
        tx("라운드별 상세 내역", 0.5, yc, 13, ACCENT, "center","bold"); yc -= 0.45
        for d in details:
            tx(f"라운드 {d['round']}  |  {d['label']}", 0.06, yc, 10, SUB, w="bold"); yc -= 0.32
            for lbl,xp,ha in [("팀명",0.06,"left"),("순위",0.47,"center"),
                               ("순위점수",0.56,"center"),("킬점수",0.67,"center"),
                               ("합계",0.77,"center"),("검증",0.87,"center")]:
                tx(lbl, xp, yc, 8.5, SUB, ha)
            yc -= 0.08; hline(yc, PANEL, 0.001); yc -= 0.26
            for j,row in enumerate(d["rows"]):
                team_n,rank_n,rs,ks,total,ok,orig = row
                rect(0.04, yc, 0.92, 0.30, "#1C2330" if j%2==0 else PANEL, 0.5)
                dname = f"{team_n}  ← {orig}" if orig and orig != team_n else team_n
                tx(dname,         0.06, yc, 8.5 if not orig or orig==team_n else 7.5)
                tx(f"{rank_n}위", 0.47, yc, 9, ha="center")
                tx(f"{rs:.1f}",   0.56, yc, 9, ACCENT, "center")
                tx(f"{ks:.1f}",   0.67, yc, 9, ha="center")
                tx(f"{total:.1f}",0.77, yc, 9, MEDAL.get(rank_n,TEXT),"center")
                tx("✓" if ok else "✗", 0.87, yc, 9, "#3FB950" if ok else "#F85149","center")
                yc -= 0.34
            yc -= 0.15

    tx("Tournament Score Calculator", 0.5, 0.12, 8, SUB, "center", a=0.5)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG, edgecolor="none")
    plt.close(fig)
    print(f"  ✓ PNG 저장 완료 → {out}")


# ═════════════════════════════════════════════════════════════
# 메인
# ═════════════════════════════════════════════════════════════

def process_files(filepaths: list[str]):
    # 1단계: 전체 팀명 수집 → canonical map
    all_names: list[str] = []
    raw: list[tuple[str, pd.DataFrame | None]] = []
    for fp in filepaths:
        try:
            df = load_csv(fp); raw.append((fp, df))
            all_names.extend(df["teamName"].unique().tolist())
        except Exception as e:
            print(f"[오류] {fp} 읽기 실패: {e}"); raw.append((fp, None))

    cmap = build_canonical_map(all_names)
    merged = [(o,c) for o,c in cmap.items() if o != c]

    print(DIVIDER); print("  토너먼트 점수 집계 시스템"); print(DIVIDER)
    if merged:
        print("\n[팀명 자동 병합]")
        print(f"  {'원본 팀명':<28} →  대표 팀명\n  {'-'*56}")
        for o,c in sorted(merged, key=lambda x:x[1]):
            print(f"  {o:<28}    {c}")
        print()
    else:
        print("\n  ✓ 모든 라운드 팀명 일치 — 병합 없음\n")

    # 2단계: 라운드별 집계
    cumulative: dict[str, float] = {}
    for rnum, (fp, df) in enumerate(raw, 1):
        fname = Path(fp).name
        print(f"[라운드 {rnum}] {fname}")
        if df is None: print("  ✗ 로드 실패, 건너뜁니다.\n"); continue

        df = apply_canonical(df, cmap)
        warns = validate_csv(df)
        if warns:
            print("  ⚠  유효성 검사:")
            for w in warns: print(f"     {w}")
        else:
            print("  ✓ 유효성 검사 통과")

        sm = extract_summary(df)
        print_round_detail(sm, rnum, fname)

        for _, r in sm.iterrows():
            rs   = RANK_SCORE_TABLE.get(int(r["rank"]), 0)
            cumulative[r["teamName"]] = cumulative.get(r["teamName"], 0) + rs + r["kill_score"]

        print_cumulative(cumulative, rnum)

        # 원본 이름 추적
        orig_map: dict[str,str] = {}
        for _, r in df.drop_duplicates("teamName").iterrows():
            orig = r.get("teamName_original", r["teamName"])
            if orig != r["teamName"]: orig_map[r["teamName"]] = orig

        drows = [
            (r["teamName"], int(r["rank"]),
             RANK_SCORE_TABLE.get(int(r["rank"]),0), r["kill_score"],
             RANK_SCORE_TABLE.get(int(r["rank"]),0) + r["kill_score"],
             abs((RANK_SCORE_TABLE.get(int(r["rank"]),0)+r["kill_score"])-r["total_score"])<0.01,
             orig_map.get(r["teamName"],""))
            for _, r in sm.sort_values("rank").iterrows()
        ]
        save_png(sorted(cumulative.items(), key=lambda x:-x[1]),
                 "토너먼트 점수표", f"라운드 {rnum} 반영  |  {fname}",
                 f"round_{rnum}_scores.png",
                 [{"round": rnum, "label": fname, "rows": drows}])

    if not cumulative: print("처리된 데이터가 없습니다."); return

    final = sorted(cumulative.items(), key=lambda x:-x[1])
    print(DIVIDER)
    print(f"  최종 토너먼트 점수표  (총 {len(filepaths)}라운드 / {len(final)}팀)")
    print(DIVIDER)
    print(f"  {'순위':>4}  {'팀명':<28} {'총점':>8}\n  {'─'*44}")
    for i,(t,s) in enumerate(final,1): print(f"  {i:>4}위  {t:<28} {s:>8.1f}")
    print(DIVIDER)

    pd.DataFrame([(i+1,t,s) for i,(t,s) in enumerate(final)],
                 columns=["최종순위","팀명","총점"]).to_csv(
        "tournament_scores.csv", index=False, encoding="utf-8-sig")
    print("\n  ✓ 최종 점수표 저장 완료 → tournament_scores.csv")

    save_png(final, "최종 토너먼트 점수표",
             f"총 {len(filepaths)}라운드 합산  |  {len(final)}팀",
             "final_scores.png")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python score_calculator.py <csv파일1> [csv파일2] ..."); sys.exit(1)
    miss = [f for f in sys.argv[1:] if not os.path.exists(f)]
    if miss: print(f"오류: 파일 없음: {miss}"); sys.exit(1)
    process_files(sys.argv[1:])
