# FangToast 多面板模板

高级模板可在本地生成多面板图，采样种子、组合顺序与统计方法见对应脚本。安装基础依赖后，额外执行 `python -m pip install -r "<skill>/requirements-advanced.txt"`。中文标题需要可用中文字体。命令在目标项目运行。

## 合成示例

```sh
python "<skill>/scripts/advanced.py" 建模 --out figures
python "<skill>/scripts/advanced.py" 参考复现 --out figures
python "<skill>/scripts/advanced.py" 科研 timeseries trend_bars --out figures
```

- [建模](../scripts/panels/generate_demo_gallery.py) 共六张。编号 01 到 06 依次为统计探索、拟合验证、优化决策、网络空间动力学、Pareto 前沿和多变量统计。可在“建模”后指定编号。
- [参考复现](../scripts/panels/reproduce_reference_gallery.py) 按整组生成 19 张，包括边缘回归、PDP、特征贡献与依赖、交互矩阵、网络、局部解释、残差分布和雨云图。部分 SHAP 形态由合成示意值绘制，不能据此解释任何真实模型。
- [科研](../scripts/panels/research_figure_gallery.py) 省略子图 ID 时生成全部九张。shap_pdp 为随机森林加固定基线的排列近似与 28 次重采样的 PDP。model_grid 在同一组合成数据上拟合 14 个模型。threshold_grid、segmented_joint、marginal_scatter 为阈值回归、分段回归与边缘散点。timeseries、trend_bars、seasonal_box、isotope 为多序列趋势、区域斜率、季节箱线和同位素过程图。
- [入口](../scripts/advanced.py) 统一调整样式与导出，取消原始示例中无统计依据的阈值星号。多面板脚本使用内置合成数据，换成项目数据时复制所需绘图函数到目标项目，明确数据列、单位、面板顺序和来源，替换生成过程与示例图注。只有真实检验才能用于显著性标注。不要直接用演示结论代替分析。
