# heplain 结果分析 PPT

- 文件：`output/ppt_heplain/heplain_results_cn.pptx`
- 幻灯片：11 张，全部有演讲者备注
- 嵌入图：7 张（ROC、训练曲线、概念地图、度数与集中度、出现次数、累计增长、两篇共现）
- `audit_pptx_quality.py`：high 0，medium 0，low 0
- 形状越界和文字与图片重叠：用坐标复查，未发现
- 没有 PowerPoint 或 LibreOffice，所以没有逐页渲染预览

图在放入 PPT 之前做过文字尺寸和碰撞检查。概念地图第一次有三处标签叠在一起，已按度数保留较远的标签后重画。共现图的节点标签从圆点上移开。

已知边界：概念地图是 t-SNE，不是原文的 UMAP。0.720 没有写成高于 8,995 篇子集的 0.661，也没有写成接近原文全库约 0.94。
