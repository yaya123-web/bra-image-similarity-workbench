# -*- coding: utf-8 -*-
from pathlib import Path
p = Path("server.py")
s = p.read_text(encoding="utf-8")
if "RETRAIN_MODEL_MARKER" in s:
    print("已存在"); raise SystemExit(0)

API = r'''

# RETRAIN_MODEL_MARKER  重训经验模型（检索反馈写入后调用，让新数据生效）
@app.post("/api/calib/retrain")
def calib_retrain(user: User = Depends(current_user)):
    """用当前全部判定重训逻辑回归，反馈数据立刻进入经验模型。"""
    import subprocess, sys
    from pathlib import Path as _P
    script = _P(__file__).resolve().parent / "train_same_classifier.py"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True,
                           text=True, timeout=300, cwd=str(_P(__file__).resolve().parent))
        lines = [x for x in (r.stdout or "").splitlines()
                 if any(k in x for k in ("样本", "基线", "LR 5", "✓", "✗", "导出"))]
        # 模型缓存要失效，下次预测才用新模型
        try:
            import same_predict
            same_predict._model = None
            same_predict._info = None
        except Exception:
            pass
        return {"ok": r.returncode == 0, "returncode": r.returncode,
                "summary": lines[-6:], "stderr": (r.stderr or "")[-300:] if r.returncode else ""}
    except Exception as e:
        raise api_error(500, "RETRAIN_FAILED", f"重训失败：{e}")


'''
anchor = '@app.get("/api/calib/retrieve-sources")'
if anchor not in s:
    raise SystemExit("锚点不存在")
s = s.replace(anchor, API + anchor, 1)
p.write_text(s, encoding="utf-8")
print("重训接口已插入")
