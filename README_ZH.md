# GUI4RFqc

**远震 P 波接收函数分阶段交互式质量控制（QC）与配套计算工具包**

[![License: MIT](https://img.shields.io/badge/License-MIT-0d6e6e.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b3a4b.svg)](pyproject.toml)
[![使用手册](https://img.shields.io/badge/使用手册-中英文%20PDF-2166ac.svg)](docs/GUI4RFqc_User_Manual_ZH.pdf)

[English](README.md) | 简体中文

---

## 简介

**GUI4RFqc** 是一套跨平台开源 Python 桌面应用程序及配套信号处理流水线，面向远震 P 波接收函数（Receiver Function, RF）的分阶段交互式质量控制。本项目基于 **Yang, Pavlis & Wang (2016)**（*BSSA*, 106(5), 1948–1962）的分阶段接收函数质控理论框架、**Pavlis & Vernon (2010)**（*Computers & Geosciences*, 36(7), 910–920）的 SEISPP `RobustSNR` 稳健迭代叠加方法，以及基于 `rf` / `ObsPy` 的 **Ligorria & Ammon (1999)** 时域迭代反褶积方法，采用纯 Python 独立净室重写并大幅扩展了多维分箱、交互预览、全链路波形溯源与可审计导出能力。

<p align="center">
  <img src="docs/figures/gather_r.png" alt="GUI4RFqc CN.ULM 实机道集图件" width="94%">
  <br>
  <em>GUI4RFqc 实机道集渲染图（内置公开台站 CN.ULM · RF0.5 · 2023 · BAZ 135–180° · p 0.04–0.05 s/km）：清晰展示约 4.1 s 的加拿大地盾莫霍面 Ps 转换波，并直观识别第 3 行反极性低信噪比异常道。</em>
</p>

## 核心特性

- **输入严格只读与全量审计：** 对输入 HDF5/CSV 元数据自动计算 SHA-256 指纹且永不原地修改；会话保存于输入目录之外的 `session.json`，一键导出 9 类结构化审计表格/参考道以及未归一化接受集 `accepted-rf.h5`。
- **质控前保留真实未归一化振幅：** 反褶积与交互质控阶段均保持未归一化 Z/R/T 波形（`RF0.5`、`RF1.0`），确保 `PKA`/`AKA`、反褶积拟合度 `F = 1 − ε` 与原始振幅参考道不受失真影响；质控完成后再通过 `gui4rfqc-normalize` 执行经读回校验的正向峰值归一化（`R_positive_peak_P_window_v2`）。
- **五维精细分箱：** 按 `(高斯宽度, 台站, UTC年份, BAZ箱, 慢度p箱)` 自动分层，支持在线调整箱宽并自动标注 `too_few` / `low_sample` / `ready` 统计状态。
- **三阶段质控与无损自动预览：**
  - **Stage 1（`Decon`）：** 反褶积前滤波 R 分量双窗信噪比 `SNR1`（`[0,50)`/`[-60,-10)` s）与 `SNR2`（`[0,10)`/`[-11,-1)` s）、反褶积残差能量比 `epsilon`、互补拟合度 `F = 1 − epsilon`、`PKA` 与 `AKA`。
  - **Stage 2（`Trace`）：** 精确数字化 `Type 4`（初动为负）、`Type 5`（尾波过大）与 `Type 6`（长周期基线漂移，线性插值精确零点扫描）。
  - **Stage 3（`Stat`）：** SEISPP `RobustSNR`（`power=1`）稳健迭代参考道、归一化权重 `SW`、有符号相关系数 `COR`、零保护 `RFQI`、有效道数 `n_eff` 与一键 **`Iterate Stat`** 迭代。
  - 修改任意规则后自动在道集与道表同步以浅黄色高亮预览候选剔除道，仅在用户按 `A` 确认后原子化提交。
- **全链路波形诊断弹窗：** 单键打开全时窗 `[-5, 85] s` Z/R/T 与 `SNR1`/`SNR2` 阴影时窗详情（`D`）、同尺度未归一化 `RF0.5` vs `RF1.0` 对比（`C`）、去仪器响应 SAC Z/N/E vs 反褶积前 Z/R/T 事件波形对比（`E`）以及 Initial vs Live 组参考道对比（*References*）。
- **高效交互审阅：** 道集与道表严格同行序同步、`RF R` / `RF ZRT` 切换、批量复选框、排序视觉截断 **`Cutoff from selection…`**（`O`）、完整 **Undo / Redo**（`J` / `U`）与全单键快捷键体系。

<p align="center">
  <img src="docs/figures/details.png" alt="Details 单道详情弹窗" width="48%">
  <img src="docs/figures/compare.png" alt="Compare RF0.5 vs RF1.0 对比弹窗" width="48%">
  <br>
  <em>左：单道 Z/R/T 与 SNR1/SNR2 时窗详情弹窗（<code>D</code>）；右：未归一化 RF0.5 与 RF1.0 并排对比弹窗（<code>C</code>）。</em>
</p>

## 正式双语使用手册（PDF）

- **中文正式使用手册（PDF）：** [docs/GUI4RFqc_User_Manual_ZH.pdf](docs/GUI4RFqc_User_Manual_ZH.pdf)（HTML 源码：[docs/manual_zh.html](docs/manual_zh.html)）
- **English User's Manual (PDF):** [docs/GUI4RFqc_User_Manual_EN.pdf](docs/GUI4RFqc_User_Manual_EN.pdf) (HTML source: [docs/manual_en.html](docs/manual_en.html))

手册参照 IRIS SAC 使用说明体例编排，完整覆盖理论公式、数据与头段格式、界面分区图解、真实 `CN.ULM` 截图、命令行工具参考、端到端实操示范与常见故障排查。

## 安装步骤

需 **Python 3.10+** 且包含 **Tk/Tcl（`tkinter`）**。

```bash
git clone https://github.com/CocoBot1991/GUI4RFqc.git
cd GUI4RFqc

python3 -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
pip install -e .
```

> **Tkinter 提示：** Debian/Ubuntu Linux 如缺少 Tk 可执行 `sudo apt-get install python3-tk`；macOS 推荐使用 Conda/Miniforge（`conda install tk`）、python.org 官方安装包或 Homebrew `python-tk`。

## 快速上手（内置公开 `CN.ULM` 测试数据）

仓库内置约 11 MB 的完整公开测试数据集 `example_data/`（采自加拿大国家地震台网 CNSN `CN.ULM` 台站 2023–2024 年 31 次远震，含 20 Hz 速度场 SAC 及 `RF0.5`/`RF1.0` 未归一化 HDF5）：

```bash
# 1. 运行非交互式自检，验证 Tk 渲染与依赖
./scripts/run_gui.sh --selftest

# 2. 启动桌面质控 GUI（默认加载内置 CN.ULM 数据）
gui4rfqc
# 等价于：python -m gui4rfqc  或  ./scripts/run_gui.sh
```

## 自有台站数据端到端流水线

```bash
# 1. 从三行 SAC 清单批量计算未归一化 RF0.5 与 RF1.0
gui4rfqc-batch \
  --manifest /path/to/project/data/waveform4rf_STA.dat \
  --waveform-root /path/to/project/waveform_rf \
  --output-root /path/to/project \
  --gauss 0.5 1.0 --workers 4

# 2. 启动交互式质控（session 路径必须位于 RF0.5/ 与 RF1.0/ 目录之外）
gui4rfqc --root /path/to/project --session /path/to/project/results/sta_qc.json

# 3. 可选：服务器无界面导出初始指标与参考道
gui4rfqc-cli --root /path/to/project --output /path/to/project/results/baseline

# 4. 对 GUI 导出的 accepted-rf.h5 执行质控后正向峰值归一化（[-0.5, +1.5] s）
gui4rfqc-normalize \
  --input /path/to/project/results/accepted-rf.h5 \
  --output /path/to/project/results/accepted-rf-norm.h5
```

## 运行单元测试

```bash
python -m unittest discover -s tests -t . -v
```

## 参考文献与致谢

本项目为基于公开文献的独立净室 Python 实现，未复制 `xtyangpsp/RFeditor` 的任何源代码。学术使用请引用：

1. **Yang, X., Pavlis, G. L., & Wang, Y. (2016).** A Quality Control Method for Teleseismic P-Wave Receiver Functions. *Bulletin of the Seismological Society of America*, 106(5), 1948–1962. https://doi.org/10.1785/0120150347（参考原型：https://github.com/xtyangpsp/RFeditor）
2. **Pavlis, G. L., & Vernon, F. L. (2010).** Array processing of teleseismic body waves with the USArray. *Computers & Geosciences*, 36(7), 910–920. https://doi.org/10.1016/j.cageo.2009.10.008
3. **Ligorria, J. P., & Ammon, C. J. (1999).** Iterative deconvolution and receiver-function estimation. *Bulletin of the Seismological Society of America*, 89(5), 1395–1400. https://doi.org/10.1785/BSSA0890051395
4. **Eulenfeld, T. (2020).** `rf`: Receiver function calculation in seismology. *Journal of Open Source Software*, 5(48), 1808. https://doi.org/10.21105/joss.01808

**公开测试数据致谢：** 内置示例数据来源于加拿大国家地震台网（CNSN，DOI `10.7914/SN/CN`）`CN.ULM` 台站（经 EarthScope Consortium SAGE FDSN 服务获取），地震目录来源于 USGS ComCat。

## 开源许可

本项目采用 [MIT License](LICENSE) 开源许可协议。
