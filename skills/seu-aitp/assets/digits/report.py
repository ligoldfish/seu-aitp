"""Create one self-contained Chinese report from a completed digits run."""
import argparse
import html
import json
import math
from pathlib import Path

import numpy as np


def esc(value):
    return html.escape(str(value))


def curve(rows, key, best):
    percent = key == "accuracy"
    label = "准确率" if percent else "损失"
    ymax = 1 if percent else max(.1, math.ceil(10 * max(
        float(row[p + key]) for row in rows for p in ("train_", "val_")
    )) / 10)
    epochs = [r["epoch"] for r in rows]
    x = lambda e: 49 + 398 * (e - epochs[0]) / max(1, epochs[-1] - epochs[0])
    y = lambda v: 202 - 180 * v / ymax
    fmt = lambda v: f"{v:.1%}" if percent else f"{v:.3f}"
    parts = [f'<section><h3>{label}</h3><svg viewBox="0 0 470 242" role="img" aria-label="每轮训练和验证{label}">'
             f'<line x1="{x(best)}" x2="{x(best)}" y1="12" y2="202" stroke="#838c96" stroke-dasharray="3 4"/>']
    for j in range(5):
        v = ymax * j / 4
        tick = f"{v:.0%}" if percent else f"{v:.2f}"
        parts.append(f'<path d="M49 {y(v)}H447" stroke="#dbe3e6"/>'
                     f'<text x="41" y="{y(v)+4}" text-anchor="end">{tick}</text>')
    for i in sorted(set(round(v) for v in np.linspace(0, len(rows)-1, min(7, len(rows))))):
        parts.append(f'<text x="{x(epochs[i])}" y="222" text-anchor="middle">{epochs[i]}</text>')
    for p, name, color in (("train_", "训练", "#006e70"), ("val_", "验证", "#c05916")):
        data = [(r["epoch"], float(r[p + key])) for r in rows]
        points = " ".join(f"{x(e):.2f},{y(v):.2f}" for e, v in data)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.4" fill="none"/>')
        for e, v in data:
            radius = 4 if e == best and p == "val_" else 2
            parts.append(f'<circle cx="{x(e)}" cy="{y(v)}" r="{radius}" fill="{color}">'
                         f'<title>第 {e} 轮 · {name}{label} {fmt(v)}</title></circle>')
    return "".join(parts) + "</svg></section>"


def matrix(y, pred):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    rows = ['<table aria-label="测试集混淆矩阵"><tr><th>真∖判</th>' +
            ''.join(f"<th>{i}</th>" for i in range(10)) + "</tr>"]
    for i, row in enumerate(cm):
        cells = [f"<tr><th>{i}</th>"]
        for j, count in enumerate(row):
            if i == j and count:
                bg = f"rgba(0,100,104,{.55+.45*count/cm.max():.3f})"
                color = "white"
            elif count:
                bg, color = "#ffdbb9", "#833808"
            else:
                bg, color = "#f1f5f5", "#829495"
            cells.append(f'<td style="background:{bg};color:{color}" title="真实 {i} · 预测 {j} · {count} 张">{count or "·"}</td>')
        rows.append("".join(cells) + "</tr>")
    return "".join(rows) + "</table>"


def examples(images, y, pred, ids):
    errors = np.flatnonzero(y != pred)
    if not len(errors):
        return "<p>测试集没有误判样本。</p>"
    out = [f"<p>共 {len(errors)} 张，按测试顺序展示前 {min(9, len(errors))} 张。下方为真实标签 → 预测标签。</p><div class='examples'>"]
    for i in errors[:9]:
        cells = "".join(
            f'<rect x="{k%8}" y="{k//8}" width="1" height="1" fill="white" fill-opacity="{float(v):.4f}"/>'
            for k, v in enumerate(images[i]) if v
        )
        out.append(f'<figure><svg viewBox="0 0 8 8" shape-rendering="crispEdges" role="img" aria-label="手写数字 {y[i]}">'
                   f'{cells}</svg><figcaption>{y[i]} → <b>{pred[i]}</b><small>原始行 #{int(ids[i])}</small></figcaption></figure>')
    return "".join(out) + "</div>"


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#152f36;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;padding:32px 24px;max-width:1120px}header{background:#103c43;color:white;padding:28px 32px;border-radius:18px}
header small{color:#91e1d3;font-weight:700;letter-spacing:2px}h1{font-size:clamp(26px,4vw,40px);line-height:1.25;margin:10px 0}
header p{color:#d8efec;margin:0}h2{font-size:20px;margin:24px 0 8px}h3{margin:0 0 8px;font-size:16px}
.grid,.stats,.examples{display:grid;gap:14px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.stats{grid-template-columns:repeat(4,1fr);margin:16px 0}
section{padding:18px 20px;background:white;border:1px solid #dfe7e7;border-radius:14px;min-width:0;break-inside:avoid}
strong{display:block;font-size:clamp(21px,3vw,30px);color:#006e70}small{display:block;color:#597076}p{margin:6px 0 14px;color:#465f65}
svg{display:block;width:100%}text{font:11px system-ui;fill:#46636a}b{color:#b34f11}.teal{color:#006e70}
table{border-spacing:3px;width:100%;table-layout:fixed;text-align:center;font-size:clamp(10px,1.6vw,14px)}th{font-weight:600;color:#46636a}
td{border-radius:4px;font-weight:650;padding:5px 0}.examples{grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0;text-align:center}
figure svg{margin:auto;background:#112f37;max-width:80px;border:4px solid #112f37;border-radius:6px}figcaption{padding-top:4px;font-weight:600}
figcaption small{font-size:11px;font-weight:400}.foot{margin-top:18px;border-left:4px solid #007579}.foot p:last-child{margin:0}
code{overflow-wrap:anywhere}.top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin:22px 0 10px}.top h2{margin:0}
@media(max-width:760px){main{padding:16px 10px}.stats{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}section,header{padding:14px}table{font-size:12px;border-spacing:2px}}
@media print{body{background:white;font-size:12px;print-color-adjust:exact}main{padding:0}section{padding:10px}header{padding:15px}.grid,.stats{gap:8px}figure svg{max-width:55px}}
"""


def build(run):
    read = lambda name: json.loads((run / name).read_text(encoding="utf-8"))
    m, history, replay, split = map(read, ("metrics.json", "history.json", "replay.json", "split.json"))
    with np.load(run / "digits.npz", allow_pickle=False) as data:
        x, y = data["x_test"], data["y_test"]
    pred = np.load(run / "test_predictions.npy", allow_pickle=False)
    correct = int(np.sum(y == pred))
    n = len(y)
    if (pred.shape != y.shape or correct != m["test_correct"] or n != m["test_count"]
            or n != replay["samples"] or not math.isclose(correct/n, m["test_accuracy"], abs_tol=1e-6)):
        raise ValueError("Metrics and test predictions disagree")
    counts = split["counts"]
    verdict = "复验通过" if replay["verified"] else "复验存疑"
    best = int(m["best_epoch"])
    output = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(m['device'])} 手写数字分类实验</title>
<style>{STYLE}</style><main>
<header><small>东南大学 · 科维德 AITP</small><h1>手写数字分类实验</h1>
<p>{esc(m['device_name'])} · {esc(m['device'])}　|　64 → 128 → 10 的 ReLU 网络　|　训练种子 {int(m['seed'])}</p></header>
<div class="stats">
<section>测试准确率<strong>{correct/n:.2%}</strong><small>正确 {correct} / {n} 张</small></section>
<section>最佳验证准确率<strong>{m['best_val_accuracy']:.2%}</strong><small>第 {best} 轮，共 {len(history)} 轮</small></section>
<section>训练循环<strong>{m['training_seconds']:.2f} 秒</strong><small>共 {int(m['steps'])} 步，含每轮验证</small></section>
<section>CPU {verdict}<strong>{replay['accuracy']:.2%}</strong><small>与训练程序预测相异 {int(replay['mismatches'])} 张</small></section>
</div>
<div class="top"><h2>训练过程</h2><span><b class="teal">● 训练</b>　<b>● 验证</b>　横轴为轮次，虚线为最佳验证轮次</span></div>
<div class="grid">{curve(history,'accuracy',best)}{curve(history,'loss',best)}</div>
<p>训练曲线按更新前的各批次输出汇总，验证曲线使用每轮结束后的权重。选择验证准确率最高的模型，若并列则选验证损失较低的一轮。重新加载第 {best} 轮的权重后，在测试集上评估一次。</p>
<h2>测试集表现</h2><div class="grid">
<section><h3>{esc(m['device'])} 混淆矩阵</h3><p>行是真实类别，列是预测类别。橙色表示误判，点表示 0 张。</p>{matrix(y,pred)}</section>
<section><h3>误判样本 · 8 × 8 原图放大</h3>{examples(x,y,pred,split['indices']['test'])}</section></div>
<section class="foot"><h3>运行与复验范围</h3>
<p>训练脚本计时 {m['program_seconds']:.2f} 秒，包含加载依赖、初始化设备、训练和测试。上方训练循环计时从首次验证结束后开始。两者均不含 SSH 连接和文件传输。</p>
<p>使用 scikit-learn 内置的 UCI 手写数字子集，按类别分层抽样。训练 {counts['train']} 张、验证 {counts['val']} 张、测试 {counts['test']} 张。
以样本为单位切分，同一书写者可能出现在多个子集中，不能据此判断对全新书写者的泛化能力。</p>
<p>使用 NumPy 在 CPU 上以 float32 重新计算导出模型的预测，逐张对照训练程序的输出。
实验目录 <code>{esc(run.resolve().name)}</code></p></section>
</main></html>"""
    target = run / "report.html"
    target.write_text(output, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run)
