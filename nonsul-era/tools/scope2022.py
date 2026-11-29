#!/usr/bin/env python3
"""2022 개정 과목명 태그 + 학교별 2028 범위 안/밖 판정 (2026-11-29 대표 결정: 상전벽해 폐지 대신 문항 표시).

  python3 tools/scope2022.py --report [경로]        # 과목 변환·범위 판정 집계만 출력(파일 안 바꿈)
  python3 tools/scope2022.py --write  [경로]        # curriculum.subjects_2022 를 채워 YAML에 씀(비어 있을 때만)
  python3 tools/scope2022.py --judge SCHOOL ID...   # 문항이 그 학교 2028 범위 안인지 판정

규칙
- 2015 → 2022 과목: 수학→공통수학, 수학Ⅰ→대수, 수학Ⅱ→미적분Ⅰ, 미적분→미적분Ⅱ, 확률과통계→확률과통계, 기하→기하.
  (2015 수학Ⅱ의 극한·미분·적분은 2022 미적분Ⅰ, 2015 미적분의 수열의 극한·여러 함수 미분·적분은 2022 미적분Ⅱ)
- 이미 version 2022 인 문항은 subjects 를 그대로 쓴다.
- 학교 범위는 admission-2028 범위표(scope_2028.csv)의 math_scope_2028 글에서 과목명을 찾는다.
  한계: 범위표 글이 계열(의약 등)을 섞어 적은 학교는 과목이 넓게 잡힐 수 있음(경북대 의치, 고려대 세종 약학). 책에 찍기 전 사람 확인.
  과목명이 하나도 없으면 '미정'(2028 모집요강 확인 필요)으로 둔다. 범위 안/밖은 YAML에 적지 않고 매번 계산한다.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

KIT = Path(__file__).resolve().parent.parent
MAP_2015_2022 = {"수학": "공통수학", "수학Ⅰ": "대수", "수학Ⅱ": "미적분Ⅰ", "미적분": "미적분Ⅱ",
                 "확률과통계": "확률과통계", "기하": "기하"}
SUBJ_2022 = ["공통수학", "대수", "미적분Ⅰ", "미적분Ⅱ", "확률과통계", "기하"]
SCOPE_CSV = Path("/mnt/project-files/admission-2028/scope/scope_2028.csv")
# 기출 DB 학교 코드 ↔ 범위표 학교명
CODE_NAME = {
    "AJOU": "아주대학교", "CAU": "중앙대학교", "CUK": "가톨릭대학교", "DDW": "동덕여자대학교", "DGU": "동국대학교",
    "DJU": "대전대학교", "DKU": "단국대학교(죽전)", "DSW": "덕성여자대학교", "EUL": "을지대학교", "EWHA": "이화여자대학교",
    "GCU": "가천대학교", "HIU": "홍익대학교", "HSN": "한신대학교", "HSU": "한성대학교", "HUFS": "한국외국어대학교",
    "HYU": "한양대학교", "HYUE": "한양대학교(ERICA)", "INHA": "인하대학교", "KAU": "한국항공대학교", "KGU": "경기대학교",
    "KHU": "경희대학교", "KKU": "건국대학교", "KMU": "국민대학교", "KNG": "강남대학교", "KNU": "경북대학교",
    "KU": "고려대학교", "KUS": "고려대학교(세종)", "KUT": "한국기술교육대학교", "KW": "광운대학교", "SGU": "서강대학교",
    "SHU": "삼육대학교", "SJU": "세종대학교", "SKKU": "성균관대학교", "SKU": "서경대학교", "SMU": "상명대학교",
    "SMWU": "숙명여자대학교", "SNUT": "서울과학기술대학교", "SSU": "숭실대학교", "SSWU": "성신여자대학교",
    "SWU": "서울여자대학교", "SYU": "신한대학교", "TUK": "한국공학대학교", "UOS": "서울시립대학교", "USW": "수원대학교",
    "YSM": "연세대학교(미래)", "YSU": "연세대학교",
}


def norm(s: str) -> str:
    return s.replace(" ", "").replace("확률과 통계", "확률과통계").replace("Ⅰ·Ⅱ", "Ⅰ,미적분Ⅱ")


def school_scopes() -> dict[str, set[str] | None]:
    """학교명 → 2028 출제 과목 집합(None = 미정)."""
    out: dict[str, set[str] | None] = {}
    if not SCOPE_CSV.exists():
        return out
    for r in csv.DictReader(SCOPE_CSV.open(encoding="utf-8-sig")):
        txt = norm(r.get("math_scope_2028") or "")
        if "보통교과" in txt and "전체" in txt:
            found = set(SUBJ_2022)
        else:
            found = {s for s in SUBJ_2022 if s in txt}
            if "미적분" in txt and "미적분Ⅰ" not in txt and "미적분Ⅱ" not in txt:
                found = set()  # 2015식 '미적분'만 적힌 경우는 판정 보류
        out[r["school"]] = found or None
    return out


def subjects_2022(it: dict) -> list[str]:
    cur = it.get("curriculum") or {}
    subs = cur.get("subjects") or []
    if str(cur.get("version")) == "2022":
        return list(subs)
    return sorted({MAP_2015_2022[s] for s in subs if s in MAP_2015_2022}, key=SUBJ_2022.index)


def judge(it: dict, school_code: str, scopes: dict) -> str:
    """'안' | '밖: 과목…' | '미정'."""
    rng = scopes.get(CODE_NAME.get(school_code, ""), None)
    if rng is None:
        return "미정"
    subs = subjects_2022(it)
    outside = [s for s in subs if s not in rng and s != "공통수학"]
    return "안" if not outside else "밖: " + "·".join(outside)


def files(paths: list[str]) -> list[Path]:
    roots = [Path(p) for p in paths] or [KIT / "items"]
    return sorted({f for r in roots for f in ([r] if r.is_file() else r.rglob("*.yaml"))})


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--report", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--judge", nargs="+", metavar=("SCHOOL", "ID"))
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    scopes = school_scopes()

    if a.judge:
        sch, ids = a.judge[0], a.judge[1:]
        idx = {f.stem: f for f in files([])}
        for i in ids:
            it = yaml.safe_load(idx[i].read_text(encoding="utf-8"))
            print(i, subjects_2022(it), judge(it, sch, scopes))
        return 0

    n = changed = 0
    tally: dict[str, int] = {}
    for f in files(a.paths):
        it = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if not isinstance(it, dict) or "curriculum" not in it:
            continue
        n += 1
        subs = subjects_2022(it)
        key = "+".join(subs) or "(없음)"
        tally[key] = tally.get(key, 0) + 1
        if a.write and not (it["curriculum"] or {}).get("subjects_2022") and subs:
            # 원문 보존: 줄 단위로 scope_2028 줄 뒤에 삽입(yaml 재직렬화로 서식이 깨지지 않게)
            lines = f.read_text(encoding="utf-8").split("\n")
            for k, ln in enumerate(lines):
                if ln.startswith("  scope_2028:"):
                    lines.insert(k + 1, f"  subjects_2022: [{', '.join(subs)}]")
                    f.write_text("\n".join(lines), encoding="utf-8")
                    changed += 1
                    break
    for k, v in sorted(tally.items(), key=lambda x: -x[1]):
        print(f"{v:5d}  {k}")
    undecided = sorted(c for c, nm in CODE_NAME.items() if scopes.get(nm) is None)
    print(f"SUMMARY items={n} written={changed} 범위표 미정 학교={len(undecided)}: {' '.join(undecided)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
