# -*- coding: utf-8 -*-
"""删除 viewDash 函数（对标看板汇总页），幂等。"""
from pathlib import Path
p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "async function viewDash()" not in s:
    print("viewDash 已删除")
    raise SystemExit(0)

start = s.index("/* ============================ 视图：对标看板 ============================ */")
end = s.index("/* ============================ 视图：机会点 ============================ */")
removed = s[start:end]
print(f"将删除 {removed.count(chr(10))} 行")
s = s[:start] + s[end:]
p.write_text(s, encoding="utf-8")
print("已删除 viewDash")
