"""W5 验收物：训练循环数据流图（2→16→1，400 个点，MSE）。

正向：X -> z -> h -> s -> loss，每站标形状
反向：loss.backward() 让每个参数拿到与自己同形状的梯度
每步：zero_grad() -> forward -> MSE -> backward() -> step()

Run: open in VS Code, click Run.  Saves 07-mlp-classify/data_flow.png
"""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# 让图中能显示中文（matplotlib 默认字体没有中文字形）
for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    try:
        font_manager.fontManager.addfont(path)
    except Exception:
        pass
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATA = "#dbe9f8"   # 数据/张量
OP = "#fde5cd"     # 运算
STEP = "#ececec"   # 每步动作
RED = "#b03030"

fig, ax = plt.subplots(figsize=(13, 5.3))
ax.set_xlim(0, 13.4)
ax.set_ylim(0, 5.3)
ax.axis("off")


def box(cx, cy, name, sub, color, w=1.15, h=0.74):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.03",
                                linewidth=1.1, edgecolor="#333", facecolor=color))
    ax.text(cx, cy + 0.13, name, ha="center", va="center", fontsize=10.5,
            weight="bold" if not sub else "normal")
    if sub:
        ax.text(cx, cy - 0.17, sub, ha="center", va="center", fontsize=8.5, color="#333")


def arrow(x1, x2, y, color="#333", lw=1.2, ms=11):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                 mutation_scale=ms, linewidth=lw, color=color))


# ---------- 正向链 ----------
Y = 4.15
items = [
    ("X", "(400, 2)", DATA, 0.75),
    ("Linear(2,16)", "", OP, 2.25),
    ("z", "(400, 16)", DATA, 3.75),
    ("ReLU", "", OP, 5.25),
    ("h", "(400, 16)", DATA, 6.75),
    ("Linear(16,1)", "", OP, 8.25),
    ("s", "(400, 1)", DATA, 9.75),
    ("MSE(s, y)", "", OP, 11.25),
    ("loss", "( )", DATA, 12.75),
]
for name, sub, color, x in items:
    box(x, Y, name, sub, color)
for i in range(len(items) - 1):
    arrow(items[i][3] + 0.60, items[i + 1][3] - 0.60, Y)

ax.text(6.7, 4.95, "正向：一批 400 个点一次穿过网络", ha="center", fontsize=10.5, color="#1a5490")

# ---------- 反向：贴着方框下方的一条箭头 ----------
ax.add_patch(FancyArrowPatch((12.75, 3.52), (0.75, 3.52),
                             arrowstyle="-|>", mutation_scale=16,
                             linewidth=1.5, color=RED))
ax.text(6.7, 3.24, "backward()：梯度沿原路返回", ha="center", fontsize=10, color=RED)

# ---------- 梯度形状（一行说明，不压框） ----------
ax.text(6.7, 2.76,
        "每个参数的梯度与参数同形状   0.weight (16,2) · 0.bias (16,) · 2.weight (1,16) · 2.bias (1,)   共 65 个数",
        ha="center", fontsize=8.6, color=RED)

# ---------- 底部：每步五动作 ----------
steps = [
    ("① zero_grad()", "清零累加的梯度"),
    ("② forward", "X → z → h → s"),
    ("③ MSE", "得标量 loss"),
    ("④ backward()", "算 65 个梯度"),
    ("⑤ step()", "改 65 个参数"),
]
ax.text(6.7, 2.18, "一个 batch 内的五步", ha="center", fontsize=10, weight="bold")
for i, (a, b) in enumerate(steps):
    x = 1.45 + i * 2.62
    box(x, 1.32, a, "", STEP, w=2.15, h=0.6)
    ax.text(x, 0.82, b, ha="center", fontsize=8.3, color="#444")

plt.tight_layout()
plt.savefig("07-mlp-classify/data_flow.png", dpi=150)
print("saved 07-mlp-classify/data_flow.png")
