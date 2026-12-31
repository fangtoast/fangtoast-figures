# FangToast 重绘画廊

[返回首页](../../README.md) · [框图制作指南](../../references/diagrams.md) · [配色规范](../../references/style.md)

四组参考图，五张对比。每张左侧是参考图，右侧是 FangToast 重绘。点击图片可查看高清 PNG。第三组的两种视频检索方法来自同一张上下排列的参考图，分开展示更方便读小字。

| 组别 | 参考内容 | 可以借鉴的画法 |
| --- | --- | --- |
| 01 | [UniPCGC](#01-unipcgc) | 用分层布局解释一个复杂编解码器 |
| 02 | [MoE-FD](#02-moe-fd) | 在总览和局部放大图之间建立对应关系 |
| 03 | [Holmes](#03a-holmes) · [DreamPRVR](#03b-dreamprvr) | 让三条输入分支和中心模块各有清楚的阅读顺序 |
| 04 | [杨泗港长江大桥](#04-杨泗港长江大桥) | 把工程场景、算法流程和结果放在同一页 |

## 01 UniPCGC

先沿上层箭头读完一次编码与解码，再看中层的分组解码，最后读底层的比特分配。橙色和蓝色箭头分别标出编码和解码，读者可以只跟其中一条路径。

[![UniPCGC 点云压缩框架原图与重绘对比](unipcgc.png)](unipcgc.png)

[相关论文 · UniPCGC](https://ojs.aaai.org/index.php/AAAI/article/download/33387/35542)

## 02 MoE-FD

左栏给出图像和文本进入模型后的完整流程。中栏展开对象和关系两条专家路由，右栏展开迭代细化。对照左栏的蓝色和珊瑚色模块，就能找到对应的细节。

[![MoE-FD 场景图生成框架原图与重绘对比](moe.png)](moe.png)

[相关论文 · Mixture-of-Experts based Feature Decoupling for Open Vocabulary Scene Graph Generation](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Mixture-of-Experts_based_Feature_Decoupling_for_Open_Vocabulary_Scene_Graph_Generation_CVPR_2026_paper.pdf#page=4)

## 03A Holmes

上方是帧级分支，下方是片段级分支，文本查询沿底部进入。两条视觉分支围绕中心的不确定性识别模块排列，右边三幅小图说明识别、聚合和匹配。

[![Holmes 视频检索框架原图与重绘对比](holmes.png)](holmes.png)

[相关论文 · Revisiting Uncertainty](https://proceedings.mlr.press/v306/li26ca.html)

## 03B DreamPRVR

与 Holmes 对照看，帧、片段和文本的入口位置相近。这里把中心位置留给扩散过程，沿上下两条回路线追踪全局寄存器如何进入两条视觉分支。

[![DreamPRVR 扩散引导视频检索原图与重绘对比](dreamprvr.png)](dreamprvr.png)

[相关论文 · Imagine Before Concentration](https://arxiv.org/abs/2604.03653)

## 04 杨泗港长江大桥

桥面和传感器放在顶部。沿中间两条路径分别读取准静态挠度和动态挠度的预测过程，再到最下方比较时序、频谱与联合预测。读图时无需跟着斜向文字旋转页面。

[![杨泗港长江大桥监测与挠度预测原图与重绘对比](bridge.png)](bridge.png)

[相关研究 · Deep-Learning Framework for Dynamic Deflection Prediction of Suspension Bridges](https://ascelibrary.org/doi/10.1061/JBENF2.BEENG-7818)

## 如何复用

从 [双分支模板](../../assets/branches.json) 开始，先改模块名称和位置，再调整箭头的折点。用 [使用指南](../usage.md) 中的自定义框图命令生成可编辑 SVG。

这些对比图是人工整理的排版案例，仓库提供 PNG 展示。论文链接用于追溯方法背景，参考截图可能经过二次编排。图中数值和曲线仅供读图，未通过本项目复现实验。参考图、照片及其他第三方素材归各自权利人所有。本目录的对比图不随代码以 MIT 许可发布。
