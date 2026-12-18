# -*- coding: utf-8 -*-
"""标题匹配方案对比：Dice vs TF-IDF 余弦 vs 词袋 Jaccard。

背景：
    id7058 是典型难例 —— 市场「孕妇内衣女孕期专用防下垂聚拢产后喂奶哺乳期胖mm怀孕期大码文胸」
    对我店「孕妇哺乳内衣女防下垂聚拢产后喂奶怀孕期专用胖mm大码文胸」，用词几乎一样但顺序不同，
    字符 bigram Dice 只给 71.2%。而 bigram 对顺序敏感，是这套指标的结构性缺陷。

    改成 TF-IDF 余弦能同时解决两件事：
    1. 顺序不敏感（按词袋算）
    2. 自动压低「内衣/文胸/女/聚拢」这类套话词的权重，突出「孕期/哺乳/前扣/大胸」这类区分词

数据：calibration/title_verdicts.json 的 35 条人工判定。

用法：
    .venv\\Scripts\\python.exe bench_title.py
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAL = ROOT / "calibration"

NOISE = re.compile(r"[\s\-_/\\·,，。、()（）\[\]【】|+*#:：;；'\"“”~!！?？]+")
# 品牌词：同一个款在不同店挂不同品牌，是纯噪声
BRANDS = ["猫人", "欧迪芬", "浪莎", "古今", "婷美", "俞兆林", "南极人", "恒源祥", "都市丽人",
          "草本初色", "ubras", "Ubras", "幸棉", "六只兔子", "帕兰朵", "帛兰朵", "润微",
          "secretworld", "SecretWorld", "cocosmart", "MiiOW", "miiow", "YOUNG", "pinpai"]


def clean(text: str) -> str:
    s = NOISE.sub("", str(text or "")).lower()
    for b in BRANDS:
        s = s.replace(b.lower(), "")
    return s


def grams(text: str, n: int = 2) -> list[str]:
    s = clean(text)
    if len(s) < n:
        return [s] if s else []
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def dice(a: str, b: str) -> float:
    A, B = set(grams(a)), set(grams(b))
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))


class Tfidf:
    """在「我店全部标题 + 市场全部标题」上统计 IDF，再算余弦。"""

    def __init__(self, corpus: list[str]):
        self.n = len(corpus)
        df = Counter()
        for t in corpus:
            df.update(set(grams(t)))
        self.idf = {g: math.log((self.n + 1) / (c + 1)) + 1.0 for g, c in df.items()}
        self.default_idf = math.log(self.n + 1) + 1.0

    def vec(self, text: str) -> dict[str, float]:
        tf = Counter(grams(text))
        if not tf:
            return {}
        total = sum(tf.values())
        return {g: (c / total) * self.idf.get(g, self.default_idf) for g, c in tf.items()}

    @staticmethod
    def cos(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        # 遍历短的
        if len(a) > len(b):
            a, b = b, a
        dot = sum(v * b.get(g, 0.0) for g, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0


def jaccard(a: str, b: str) -> float:
    A, B = set(grams(a)), set(grams(b))
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def main():
    data = json.loads((CAL / "title_verdicts.json").read_text(encoding="utf-8"))
    rows = [r for r in data["verdicts"] if r.get("title_best") and r.get("market_title")]
    print(f"可用样本 {len(rows)} 条（同款 {sum(1 for r in rows if r['truth']=='same')} / "
          f"不同款 {sum(1 for r in rows if r['truth']=='diff')}）")

    # IDF 语料：这批标题 + 我店标题池（用数据库里的全量更准，这里先用样本自身 + 常见套话）
    corpus = [r["market_title"] for r in rows] + [r["title_best"] for r in rows]
    tfidf = Tfidf(corpus)

    methods = {
        "bigram Dice（现状）": lambda a, b: dice(a, b),
        "bigram Jaccard": lambda a, b: jaccard(a, b),
        "TF-IDF 余弦": lambda a, b: Tfidf.cos(tfidf.vec(a), tfidf.vec(b)),
    }

    print("\n" + "=" * 74)
    print(f"{'方法':<20}{'同款均值':>10}{'不同款均值':>11}{'差距':>9}{'最优切点':>9}")
    print("=" * 74)

    best_of = {}
    for name, fn in methods.items():
        s_same, s_diff = [], []
        for r in rows:
            v = fn(r["market_title"], r["title_best"])
            (s_same if r["truth"] == "same" else s_diff).append(v)
        m1, m2 = sum(s_same) / len(s_same), sum(s_diff) / len(s_diff)
        # 扫最优切点
        best = (0, 0, 0)
        for step in range(40, 100):
            t = step / 100
            tp = sum(1 for v in s_same if v >= t)
            fp = sum(1 for v in s_diff if v >= t)
            if tp + fp and (tp / (tp + fp)) > best[0]:
                best = (tp / (tp + fp), t, tp)
        best_of[name] = (best[1], best[0])
        print(f"{name:<20}{m1:>10.4f}{m2:>11.4f}{m1-m2:>9.4f}{best[1]:>9.2f}")

    print("\n" + "=" * 74)
    print("按各自最优切点，看能抓回多少同款（共 %d 条）" % sum(1 for r in rows if r['truth'] == 'same'))
    print("=" * 74)
    for name, fn in methods.items():
        t, prec = best_of[name]
        tp = sum(1 for r in rows if r["truth"] == "same" and fn(r["market_title"], r["title_best"]) >= t)
        fp = sum(1 for r in rows if r["truth"] == "diff" and fn(r["market_title"], r["title_best"]) >= t)
        print(f"  {name:<20} 切点 {t:.2f}  抓对 {tp}  误判 {fp}  精确率 {prec:.0%}")

    # 难例专门看
    print("\n" + "=" * 74)
    print("难例 id7058（图 84.3% + 标题 71.2%，人工判同款）")
    print("=" * 74)
    r = next((x for x in rows if x["id"] == 7058), None)
    if r:
        for name, fn in methods.items():
            print(f"  {name:<20} {fn(r['market_title'], r['own_title']):.4f}")

    print("\n结论：看「差距」列，差距越大正负越容易分开。")


if __name__ == "__main__":
    main()
