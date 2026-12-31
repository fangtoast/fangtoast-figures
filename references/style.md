# FangToast 视觉规范

以 [palette.json](../assets/palette.json) 为准。运行 `scripts/render.py palette` 可生成可编辑色卡。默认白底、深墨文字 #11151A、浅灰蓝网格 #DCE2EA。保留有意义的空白，不给图面加品牌水印。英文优先 Comic Sans MS，回退 Comic Neue 或 DejaVu Sans，中文优先微软雅黑或 Noto Sans CJK SC。公式用 STIX 或 Times New Roman。字体文件不随包分发。

| 角色 | 数据填充 | 数据线 | 框图填充 | 框图描边 |
|---|---|---|---|---|
| 输入、基线 | #A6CBE8 | #3F6FA5 | #CCE5F6 | #27669A |
| 融合、主方法 | #F39C93 | #D6453D | #F8D1C9 | #CF533E |
| 输出、对照 | #A8DFC2 | #237A57 | #C9E9DC | #007E78 |
| 局部分支 | #D6C2E8 | #6D4C94 | #E6DDF6 | #7052AD |
| 辅助信息 | #FAD5A5 | #C4711B | #FAD5A5 | #C4711B |
| 中性操作 | #D5DAE0 | #11151A | #FFFFFF | #11151A |

框图角色依次为 input、fusion、output、local、auxiliary、operation。主流程使用墨色实线，反馈和注入可用 #AB345E 虚线，冻住和可训练模块还应配文字或图标。跨图同一方法固定色义。

结果图采用四边 1.35 pt 轴框、内刻度、0.75 pt 浅虚线网格。两组比较默认蓝方块虚线与珊瑚红圆点实线。三组比较按基线、对照、主方法使用蓝、绿、红。柱体用浅色填充，边线宽 1.15 pt，沿用填充色，将 RGB 三个通道值各降低 18%。图例色块使用相同描边。分组柱的误差棒为 0.95 pt 深墨线，端帽半宽 2.2 pt。数值用深色，区间带降低透明度。分类色最多六种，超出时拆分分面。相关矩阵固定 −1 到 1，零点接近白色。其他发散量须按其实际定义选中心和单位。

新图型可以复用 [theme.py](../scripts/theme.py) 中的 setup、frame、legend_style 和配色色值。设置 SVG 文字保留，PDF 字体嵌入，位图默认 300 dpi。最终按论文实际列宽检查字号和黑白可读性。
