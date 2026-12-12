"""W5 验收物：训练循环数据流图（2→16→1，400 个点，MSE）。

正向：X -> z -> h -> s -> loss，每站标形状
反向：loss.backward() 让每个参数拿到与自己同形状的梯度
每步：zero_grad -> forward -> loss -> backward -> step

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

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13.4)
ax.set_ylim(0, 6.2)
ax.axis("off")

DATA = "#dce9f7"   # 数据/张量
OP = "#fbe3cd"     # 运算


def box(cx, cy, name, sub, color, w=1.15, h=0.78):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.04",
                                linewidth=1.2, edgecolor="#333", facecolor=color))
    ax.text(cx, cy + 0.13, name, ha="center", va="center", fontsize=11, weight="bold")
    if sub:
        ax.text(cx, cy - 0.19, sub, ha="center", va="center", fontsize=8.5, color="#444")


def arrow(x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.3, color="#333"))


Y = 4.5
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

# 正向标注
ax.text(6.7, 5.35, "forward: 一批 400 个点一次穿过网络", ha="center", fontsize=10.5, color="#1a5490")

# 反向：一条大箭头从右回到左
ax.add_patch(FancyArrowPatch((12.75, Y - 0.55), (0.75, Y - 0.55),
                             arrowstyle="-|>", mutation_scale=18,
                             linewidth=1.6, color="#a33", linestyle="-",
                             connectionstyle="arc3,rad=0.0"))
ax.text(6.7, Y - 0.30, "backward(): 梯度沿原路返回", ha="center", fontsize=10.5, color="#a33")

ax.text(6.7, 3.15,
        "每个参数拿到的梯度，形状与自己相同：\n"
        "0.weight (16,2)   0.bias (16,)   2.weight (1,16)   2.bias (1,)",
        ha="center", fontsize=9.5, color="#a33")

# 底部：每步的五件事
steps = [
    ("① zero_grad()", "清零累加的梯度"),
    ("② forward", "X -> z -> h -> s"),
    ("③ MSE", "得标量 loss"),
    ("④ backward()", "算 65 个梯度"),
    ("⑤ step()", "改 65 个参数"),
]
for i, (a, b) in enumerate(steps):
    x = 1.3 + i * 2.6
    box(x, 1.15, a, "", "#eeeeee", w=2.05, h=0.62)
    ax.text(x, 0.62, b, ha="center", fontsize=8.5, color="#444")

ax.text(6.7, 2.05, "一个 batch 内的五步", ha="center", fontsize=10.5, weight="bold")

plt.tight_layout()
plt.savefig("07-mlp-classify/data_flow.png", dpi=150)
print("saved 07-mlp-classify/data_flow.png")

# 同时打印文字版（ASCII）
print()
print("X (400,2) -[Linear(2,16)]-> z (400,16) -[ReLU]-> h (400,16)")
print("          -[Linear(16,1)]-> s (400,1) -[MSE(s,y)]-> loss ()")
print()
print("backward(): 0.weight (16,2) | 0.bias (16,) | 2.weight (1,16) | 2.bias (1,)")
print("每步: zero_grad -> forward -> MSE -> backward -> step (65 参数)")
