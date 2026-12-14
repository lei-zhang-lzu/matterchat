"""生成智语小悠小程序功能与模型总览图。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "智语小悠_功能模型总览图.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# 配色
C = {
    "client": "#E3F2FD",
    "gateway": "#FFF3E0",
    "gpu_mc": "#E8F5E9",
    "gpu_sc": "#F3E5F5",
    "cloud": "#ECEFF1",
    "model": "#FFFFFF",
    "arrow": "#546E7A",
    "title": "#94070A",
    "border_client": "#1565C0",
    "border_gw": "#EF6C00",
    "border_mc": "#2E7D32",
    "border_sc": "#6A1B9A",
    "border_cloud": "#607D8B",
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, fc, ec, title=None, lines=None, fs_title=9, fs=7.5, lw=1.5):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(rect)
    ty = y + h - 0.35
    if title:
        ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=fs_title, fontweight="bold", color="#212121")
        ty -= 0.42
    if lines:
        for line in lines:
            ax.text(x + 0.15, ty, line, ha="left", va="top", fontsize=fs, color="#333333")
            ty -= 0.32
    return (x + w / 2, y), (x + w / 2, y + h)


def arrow(ax, p1, p2, text=None, style="-|>", color=None):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=style, mutation_scale=12,
        linewidth=1.2, color=color or C["arrow"],
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(a)
    if text:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my + 0.12, text, ha="center", va="bottom", fontsize=6.5, color="#455A64")


def build():
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 11)
    ax.axis("off")

    ax.text(8, 10.55, "智语小悠微信小程序 — 功能与模型总览", ha="center", va="center",
            fontsize=18, fontweight="bold", color=C["title"])
    ax.text(8, 10.15, "MatterChat · SCIGEN · Claude · RAG · SISSO", ha="center", va="center",
            fontsize=10, color="#666666")

    # ── 客户端 ──
    box(ax, 0.4, 7.0, 15.2, 2.5, C["client"], C["border_client"],
        "微信小程序「智语小悠」",
        [
            "【通用页签】多轮对话 · 图片/文件附件 · 联网搜索",
            "【材料页签】MP/CIF 加载 · 中文性质问答 · RAG 开关 · 异步轮询",
            "【结构页签】几何约束选择 · SCIGEN 生成 · GNN 筛选 · 一键导入问答",
            "跨页签材料记忆 material_memory.db → 注入通用对话上下文",
        ], fs_title=10)

    # ── 网关 ──
    _, gw_top = box(ax, 1.2, 5.5, 13.6, 1.2, C["gateway"], C["border_gw"],
                    "Flask HTTPS 网关  :5000 / :5003",
                    ["微信登录鉴权 · Claude/MatterChat/SCIGEN 代理 · SQLite 异步任务队列"], fs_title=9.5)

    # ── MatterChat GPU ──
    box(ax, 0.4, 0.5, 9.6, 4.7, C["gpu_mc"], C["border_mc"],
        "MatterChat FastAPI  :8000  (GPU · conda matterchat_5080)",
        None, fs_title=9.5)

    # MatterChat 内部模型块
    models_mc = [
        (0.7, 3.55, "CHGNet\n(GNN 结构编码器)", "MPtrj 预训练\n原子图+键图 → 64维"),
        (2.55, 3.55, "Q-Former\n(桥接 Transformer)", "32 query token\nCross-Attention"),
        (4.4, 3.55, "Mistral-7B-Instruct\n(冻结 LLM)", "beam=5 文本生成\n12 类性质问答"),
        (6.55, 3.55, "RAG 检索增强", "128,609 MP 结构\nCHGNet 嵌入 top-2 融合"),
        (0.7, 1.55, "SISSO 描述符", "Bartel 2018 闭式公式\nΔHf → ΔGf(T)"),
        (2.55, 1.55, "性质指纹缓存", "晶体几何哈希\n重复提问秒级返回"),
        (4.4, 1.55, "property_specs", "12 类性质\n中文→英文映射"),
        (6.55, 1.55, "pymatgen Structure", "CIF / MP 统一输入\n会话 cached_embed"),
    ]
    for x, y, t, sub in models_mc:
        box(ax, x, y, 1.65, 1.55, C["model"], C["border_mc"], t, [sub], fs_title=7.5, fs=6.5, lw=1.0)

    # MatterChat 内部箭头
    arrow(ax, (1.525, 3.55), (2.55, 4.0))
    arrow(ax, (3.375, 3.55), (4.4, 4.0))
    arrow(ax, (5.225, 3.55), (5.8, 4.0))
    arrow(ax, (1.525, 3.1), (1.525, 3.55), style="-|>")
    ax.text(5.0, 4.35, "结构软提示 + 问题 token → 生成回答", ha="center", fontsize=7, color="#2E7D32")

    # ── SCIGEN GPU ──
    box(ax, 10.4, 0.5, 5.2, 4.7, C["gpu_sc"], C["border_sc"],
        "SCIGEN FastAPI  :8001  (GPU · conda SCIGEN)",
        None, fs_title=9.5)

    models_sc = [
        (10.7, 3.2, "约束扩散模型", "Kagome/蜂窝\n三角/方形 motif"),
        (12.55, 3.2, "GNN 稳定性筛选", "生成结构\n热力学 screening"),
        (10.7, 1.2, "CIF 输出", "1–20 结构/批\n异步 GPU 任务"),
    ]
    for x, y, t, sub in models_sc:
        box(ax, x, y, 1.65, 1.55, C["model"], C["border_sc"], t, [sub], fs_title=7.5, fs=6.5, lw=1.0)
    arrow(ax, (11.525, 3.2), (12.55, 3.75))
    arrow(ax, (13.375, 3.2), (13.375, 2.75))
    ax.text(12.0, 4.35, "生成 → 筛选 → CIF", ha="center", fontsize=7, color="#6A1B9A")

    # ── 云端 / 外部 ──
    box(ax, 10.4, 5.5, 2.4, 1.2, C["cloud"], C["border_cloud"],
        "Claude API", ["Anthropic 云端\n通用对话 LLM"], fs_title=8.5, fs=7)
    box(ax, 13.0, 5.5, 2.6, 1.2, C["cloud"], C["border_cloud"],
        "Materials Project", ["mp-api 结构/形成能\n服务端 MP_API_KEY"], fs_title=8.5, fs=7)

    # ── 层间箭头 ──
    arrow(ax, (4, 7.0), (4, 6.7), text="wx.request 轮询")
    arrow(ax, (8, 7.0), (8, 6.7))
    arrow(ax, (12, 7.0), (12, 6.7))
    arrow(ax, (4, 5.5), (4, 5.2))
    arrow(ax, (8, 5.5), (8, 5.2))
    arrow(ax, (11.6, 5.5), (11.6, 5.2), text="HTTPS 代理")
    arrow(ax, (14.3, 5.5), (7.3, 5.2), text="MP 拉取")
    arrow(ax, (13.0, 2.0), (8.0, 2.0), text="CIF 导入材料页签", style="-|>")
    arrow(ax, (7.3, 5.2), (7.3, 4.75))

    # 图例
    legend_items = [
        mpatches.Patch(facecolor=C["client"], edgecolor=C["border_client"], label="客户端"),
        mpatches.Patch(facecolor=C["gateway"], edgecolor=C["border_gw"], label="网关层"),
        mpatches.Patch(facecolor=C["gpu_mc"], edgecolor=C["border_mc"], label="MatterChat GPU 服务"),
        mpatches.Patch(facecolor=C["gpu_sc"], edgecolor=C["border_sc"], label="SCIGEN GPU 服务"),
        mpatches.Patch(facecolor=C["cloud"], edgecolor=C["border_cloud"], label="云端/外部 API"),
    ]
    ax.legend(handles=legend_items, loc="lower center", ncol=5, fontsize=8,
              frameon=True, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"已生成: {path}")
