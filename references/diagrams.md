# 框图与参考复刻

| 模板 | 用途 | 可复用结构 |
|---|---|---|
| [pipeline](../assets/pipeline.json) | 数据流程 | 横向串联 |
| [branches](../assets/branches.json) | 并行网络 | 分支、编码器、跨区汇聚 |
| [feedback](../assets/feedback.json) | 循环优化 | 端口折线、反馈虚线、加法节点 |

把模板复制为项目中的 `network.json`。调用 `python "<skill>/scripts/render.py" diagram --spec network.json --out figures/model-A`。成品在 `figures/model-A/diagram`。每个方案使用不同输出目录，重复运行会更新同名文件。

- `size` 是宽高，左上角为原点。面板与节点的 `box` 依次为 x、y、宽、高。面板按绘制顺序排列，给标题预留约 45 个单位。
- `nodes` 中每项有唯一英文 `id`、`label`、`role`、`box`。形状可选 box、encoder、decoder、circle。圆形宽高相同。文字用 JSON 换行符分行，可指定 `font` 字号。数学公式用 Matplotlib mathtext。
- `edges` 的 `from` 和 `to` 使用 `节点ID.E` 形式。N、E、S、W 表示上、右、下、左边中点。`via` 为折点坐标数组，`dash` 控制虚线，`color` 可选 ink 或 accent。移动模块后检查折点。节点边框、文字、箭头和折线有独立 SVG ID。
- `labels` 是 [x, y, 文字] 列表。先布置主路径，再向外绕行反馈线。汇合操作在原图有明确定义时区分相加、拼接和注意力融合。

复刻时优先保留模块语义、拓扑和相对层级。超出模板能力的密集网络、体素、桥梁等，按子系统创建带语义 ID 的 SVG 分组，复用色表。照片、医学影像和无原始数据的曲线可作为独立内嵌图层，披露分辨率与来源。不要把整张截图冒充可编辑重绘。

对比图默认左侧“原图”、右侧“FangToast 风格”，等宽等比，给每组单独导出。多图海报按边界分别取图，保留原始署名及必要说明。原素材和论文数据与可分发模板分开保存。
