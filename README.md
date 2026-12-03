# ImmersiveAudio · 沉浸声

**物理参数驱动的 Windows 实时双耳空间音频引擎与桌面控制台（当前版本 `v5.5`）**

ImmersiveAudio 通过虚拟声卡实时截获系统全局双声道音频，利用**实测双耳房间脉冲响应（Measured BRIR）**与**物理几何声学建模**双渲染内核，为普通有线/无线耳机提供六种低延迟聆听空间：**标准（直通）**、**背景音乐三档空间（我的房间 / 客厅 / 咖啡馆）**、**7.1.2 虚拟影院（Cinema）** 与 **7.1.2 全息空间音效（360 Spatial Sound）**。

---

## 核心架构与特性

- **双声学内核架构（`immersive/engine.py`, `immersive/brir.py`, `immersive/room.py`）**
  - **实测房间核（默认）**：内置 4 组差异化人工头（`Neumann KU100`、`KEMAR 大耳廓`、`KEMAR 标准耳`、`B&K HATS 4128`）共 20 套实测 BRIR（源自 `ASH-Listening-Set`, CC BY-NC-SA 4.0），搭载 `FDLMultiConv` 频域分区卷积与早/晚软切分，支持 `HeSuVi 14ch / Impulcifer WAV / True-Stereo 4ch / 2ch WAV` 外部自定义导入。
  - **物理合成核**：基于镜像声源法（六墙差异化吸声、声源离轴指向性衰减、ISO 9613-1 空气吸收）、刚性球散射近场 DVF 补偿（`nearfield.py`）与 8 阶互质 Hadamard FDN 扩散网络构建可微调虚拟房间。
- **BGM 远场退让与注意力保护链路（`immersive/dsp.py`）**
  - **物理距离阶梯与高仰角吊顶**：通过早/晚反射配平将实测三档 DRR 精确拉开为 `+6.5 dB → +1.5 dB → -1.5 dB`，咖啡馆模式采用 `ASH Studio C E+30°` 高仰角实测吊顶 BRIR。
  - **毫秒级双包络瞬态柔化（`TransientShaper`）**：`1.2 ms` 前瞻与 `0.35 ms / 32 ms` 快慢包络对比，温和柔化突发打击乐与齿音前缘（实测峰值削减 `-7.4 dB`），完整保留稳态音色与高频通透度。
  - **人声定向退远（`Vocal Recess`）**：基于 `WOLACenterSplitter` 分离 `240 Hz–5.2 kHz` 居中人声并推入房间侧后漫射，面板提供 `0–100%` 实时滑杆调节。
- **7.1.2 多声道上混与流式去混响（`immersive/dsp.py`）**
  - **在线 WPE 去混响（`OnlineDereverb`）**：进入大房间或上混前轻度剥薄原曲自带混响拖尾，避免双重混响发糊。
  - **Bin 级 WOLA 相干性分离（`WOLACenterSplitter`）**：`2048` 点零填充线性卷积 + 7-bin 频域平滑与快攻慢放非对称平滑，实现零相位差能量守恒上混。
  - **影院与空间音效专项**：包含 `ScreenDepthMatcher`（透声银幕高频微柔化、`215 Hz` 障板丰满度与 `3.2 ms` 背墙微反射）、`CinemaLFE`（`28–102 Hz` 四阶限带 + `58 Hz` 动态冲击）与 `TransientReverbGate`（高频瞬态突发时自动退避晚期混响）。
- **通用 10 段 AutoEQ 耳机补偿与选耳向导（`immersive/hpeq.py`, `immersive/webui.py`）**
  - 内置 18 款主流耳机官方 AutoEQ 实测 10 段 PEQ，支持读取/粘贴任意 `ParametricEQ.txt`（覆盖 5000+ 型号），自动执行 `100 Hz–8 kHz` 粉噪感知响度归一化，支持 `0–100%` 补偿强度调节及按输出设备名自动记忆匹配。
  - 内置 **30 秒选耳向导**：生成「前 3 声正前 → 中 3 声正后 → 水平 360° 绕头」双耳试听（自动叠加当前耳机 AutoEQ），辅助挑选最贴合自身耳廓的头模。
- **原生桌面控制台与托盘驻留（`immersive/main.py`, `immersive/webui.py`）**
  - 提供 2D 实时空间声场雷达、16 段对数频谱曲线、双通道峰值表、四维声学微调台及 4 秒内置合成试听；关闭窗口自动最小化至系统托盘后台运行，支持 `1–6` 全局快捷键切换与异常退出自动设备还原。

---

## 监听模式矩阵

| 模式 ID | 名称 | 渲染支路 | 声学定位与适用场景 |
| :--- | :--- | :--- | :--- |
| **`standard`** | **标准** | 直通旁路 | 无空间渲染直通（仍支持 AutoEQ），用于 A/B 参考对比 |
| **`myroom`** | **我的房间** | BGM 近场 | 桌面近场监听（`0.72 m`, `DRR +6.5 dB`），结像凝聚、人声清晰 |
| **`living`** | **客厅** | BGM 中场 | 居室声场（`1.95 m`, `DRR +1.5 dB`），呈现自然房间墙面早期反射 |
| **`cafe`** | **咖啡馆** | BGM 远场 | 高空吊顶漫射（`E+30°`, `DRR -1.5 dB`），声场退远宽阔、瞬态柔和低干扰 |
| **`cinema`** | **影院** | 7.1.2 上混 | 商业混音棚声学（`15.5×20.4×7.9 m`, `RT60 0.50 s`）+ 银幕景深 + 限带 LFE + 瞬态保护 |
| **`spatial`** | **空间音效** | 7.1.2 上混 | 全息球形声场（前方凝聚人声焦点 + 360° 侧后环绕 + 穹顶高度层） |

---

## 快速上手（Windows）

### 1. 环境准备与源码运行

1. 下载并安装虚拟声卡驱动（用于捕获系统全局音频）：[VB-CABLE Virtual Audio Device](https://vb-audio.com/Cable/)。
2. 准备 Python 3.10+ 环境并安装依赖：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. 启动桌面控制台或命令行版本：

```bash
python app_entry.py --portable   # 启动桌面控制台（或直接运行 启动沉浸声.bat）
python cli.py                    # 命令行交互运行
python cli.py --bench            # 离线性能基准测试（无需声卡）
```

### 2. 本地打包单文件安装包（可选）

```bash
python build.py
```

构建产物输出至 `dist/ImmersiveAudio.exe`、`dist/沉浸声-Setup.exe` 与 `dist/沉浸声.zip`。如需在安装包中内嵌静默虚拟声卡安装器，打包前请将官方 VB-CABLE 驱动文件放入 `immersive/vbcable/`（参见 [immersive/vbcable/README.md](immersive/vbcable/README.md)）。

### 3. 自动音频路由与安全还原

- 启动处理时程序自动将系统默认输出切换至虚拟声卡，**停止或退出时自动还原**为原耳机/扬声器设备；
- 即使遭遇异常强制结束进程，下次启动时程序会自动恢复先前的默认播放设备，也可随时执行 `ImmersiveAudio.exe --restore` 立即还原；
- 面板中确认**输出**为物理耳机、**输入**为虚拟声卡回环端点即可工作。

---

## 客观性能与评测工具

### 离线基准实测（`v5.5`，48 kHz / 1024 采样分块，`cli.py --bench`）

| 模式 | 实测 BRIR 内核（`measured`）实时率 | 物理合成内核（`synthetic`）实时率 |
| :--- | :---: | :---: |
| **标准** | `6416.2×` | `6018.7×` |
| **我的房间** | `26.7×` | `22.6×` |
| **客厅** | `18.4×` | `14.5×` |
| **咖啡馆** | `18.1×` | `11.1×` |
| **影院** | `12.5×` | `11.5×` |
| **空间音效** | `12.2×` | `11.1×` |

> 端到端实时延迟取决于声卡缓冲，有线连接通常为 `40–70 ms`；蓝牙耳机无线链路自身会额外引入 `150–250 ms` 延迟，观影场景建议使用有线耳机。

### 客观指标回归与 MUSHRA-lite 盲听评测

项目提供完整的客观指标评测、端到端路由校验与双盲听测工具：

```bash
python tools/eval_engine.py          # 输出实时率、频谱质心、IC、BRIR DRR 与混响时序检查
python tools/e2e_check.py            # 虚拟声卡 → 引擎 → 物理设备回环全链路自检
python tools/make_testtracks.py      # 从 Archive.org 下载并生成开放授权测试音频（需 soundfile）
python tools/blindtest.py            # 启动浏览器端 MUSHRA-lite 双盲评测（支持响度对齐与随机代号）
```

盲听评分建议采用 MUSHRA 习惯（`100` 表示无损参考听感，3.5 kHz 低通锚点通常低于 `20`；若锚点评分超过 `40`，建议将该轮次剔除统计以保证主观分辨力），结果落盘于 `results/`。

---

## 项目结构

```text
immersive-audio/
├─ app_entry.py            # 桌面端打包入口（PyInstaller）
├─ cli.py                  # 命令行入口与离线基准测试（--bench）
├─ build.py                # 单文件安装包与分发包构建脚本
├─ requirements.txt        # 核心运行时与打包依赖
├─ 启动沉浸声.bat           # 桌面版快捷启动脚本
├─ blindtest.bat           # 盲听评测服务启动脚本
├─ immersive/              # 核心引擎包
│   ├─ engine.py           #   双内核编排、模式矩阵与分带标定（VERSION = '5.5'）
│   ├─ brir.py             #   实测 BRIR 管理器与 HeSuVi / Impulcifer WAV 导入
│   ├─ hpeq.py             #   10 段 AutoEQ 耳机补偿与设备自动匹配
│   ├─ room.py             #   六墙差异化镜像源与 Hadamard FDN 晚期混响
│   ├─ dsp.py              #   FDL 卷积、OnlineDereverb、TransientShaper、WOLA、LFE 等
│   ├─ hrtf.py             #   时延对齐频谱 HRTF 插值
│   ├─ nearfield.py        #   刚性球散射最小相位近场 DVF
│   ├─ audio.py route.py   #   WASAPI 回环采集、自适应时钟漂移重采样与默认设备切换
│   ├─ webui.py main.py    #   PyWebView 桌面控制台与系统托盘托管
│   ├─ calib.json          #   预标定参数表（CALIB_VERSION = 19）
│   ├─ brir_data/          #   内置 4 组人工头实测 BRIR（ASH-Listening-Set）
│   ├─ hrtf_data/kemar.npz #   MIT KEMAR 扩散场均衡 HRIR 数据
│   └─ vbcable/            #   VB-Cable 放置说明（不含闭源驱动二进制）
├─ tools/                  # 离线评测、盲听、标定、BRIR/HRTF 预处理与房间推导工具
├─ docs/                   # 声学设计与物理参数基准文档
└─ testaudio/credits.json  # 开放授权盲测曲目元数据
```

---

## 技术文档与演进记录

### 近期核心版本摘要（完整记录见 [CHANGELOG.md](CHANGELOG.md)）

- **v5.5（2026-12-03）**：针对「BGM 三档距离层次不足」「瞬态打击乐抢占注意力」「原曲混响叠加发糊」与「单一耳廓模适配局限」问题，通过 `FDLMultiConv` 早/晚比配平与 `E+30°` 高仰角实测吊顶 BRIR 拉开三档 DRR 阶梯，引入 `TransientShaper`、`Vocal Recess`、`OnlineDereverb` 与 bin 级 `WOLACenterSplitter`，并集成 4 组实测人工头选耳库、30 秒选耳向导及关闭最小化至托盘驻留机制。
- **v5.0（2026-12-03）**：针对纯合成房间高频自然度上限与通用耳机频响偏差问题，引入 `ASH-Listening-Set` 全带宽实测 BRIR 引擎与 10 段通用 AutoEQ 补偿层，并修复早期版本中 `LAYOUTS` 方位角正负号反转与耳廓谱平均糊化缺陷。
- **v4.5（2026-11-04）**：针对耳机观影对白干涩贴耳、低频提升污染人声与瞬态音效被混响淹没问题，引入 `ScreenDepthMatcher`、`CinemaLFE`（28–102 Hz 限带）与 `TransientReverbGate`，移除冗余 `hall` 模式并将上混架构升级为 7.1.2 影院与 7.1.2 全息空间音效。
- **v2.0 – v4.4（2026-11-03 – 11-04）**：依次解决直达声低通/混响带限发闷、晚期混响超前直达时序错乱、宽带 DRR 标定引发低频混响堆积、上混中置相减相位错位与 FDN 能量断层回声问题（详见 [CHANGELOG.md](CHANGELOG.md)）。

### 详细声学文档

- [BGM 空间化声学设计与升级报告](docs/BGM空间化声学设计与升级报告.md)
- [影院与空间音效声学架构报告](docs/影院与空间音效声学架构报告.md)
- [房间物理参数推导基准](docs/物理参数基准.md)

---

## 已知边界、开源许可与免责声明

- **系统环境限制**：需要配合虚拟声卡（如 VB-CABLE）使用；采用 WASAPI 独占模式播放的软件（部分专业播放器或游戏）会绕过系统混音器从而无法被捕获。
- **算法适用边界**：上混链路基于通道间相干性分离中置声源，遇到主唱偏离中置的特殊混音时分离度会下降；静态双耳渲染不包含头部追踪（Head Tracking）。
- **开源许可与第三方致谢**：
  - 本项目源代码基于 [MIT License](LICENSE) 开源；
  - `immersive/brir_data/` 内置实测 BRIR 源自 [ASH-Listening-Set](https://github.com/ShanonPearce/ASH-Listening-Set)，遵循 **CC BY-NC-SA 4.0（非商业署名-相同方式共享）** 协议；
  - `immersive/hrtf_data/kemar.npz` 源自 MIT Media Lab KEMAR HRTF 公开测量数据（Gardner & Martin, 1994）；
  - 耳机补偿预设参考公开测量项目 [AutoEq](https://github.com/jaakkopasanen/AutoEq)。
- **免责声明**：本项目为面向个人学习、科研与声学验证的独立开源项目。「360 Reality Audio」「360 Upmix」「Digital Cinema Sound」等为相关权利方商标，本项目与之无隶属或官方关联，亦不包含任何商业私有算法或硬件调音资产。
