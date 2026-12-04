# 结构化梅尔起点（StructuredMelBuilder）——DiffSinger 浅扩散初始梅尔来源替换

本文档说明如何在 DiffSinger 中用一个**物理结构化的梅尔谱构造器**替换浅扩散
（shallow diffusion）的初始梅尔来源，同时保持扩散主干与 NSF-HiFiGAN 声码器不变。
原始辅助梅尔解码器（auxiliary mel decoder）完整保留，作为 fallback 与 A/B 对照。

---

## 1. 总体思路

DiffSinger 的浅扩散流程为：

```
condition (FastSpeech2 编码) ──► auxiliary mel decoder ──► src_mel
                                                          │
                            shallow diffusion (T_start) ◄─┘──► mel_pred ──► NSF-HiFiGAN ──► wav
```

本实现只替换 `src_mel` 的来源：

```
txt_tokens / mel2ph / f0 / energy
        │
        ▼
StructuredMelBuilder  (modules/initial_mel/)
        │  音素类型软掩码 → 谐波谱线（n·F0）→ 共振峰乘性包络
        │  → 噪声填充 → 边界交叉淡化 → 对数压缩
        ▼
src_mel (log-e mel, [B, T, 128])  ──►  shallow diffusion  ──►  NSF-HiFiGAN
```

**不做波形域合成**：所有构造都在 FFT/梅尔域完成。谐波谱线被放置在 DiffSinger
自身 mel 提取器使用的同一 FFT 网格上（`utils/binarizer_utils.get_mel_torch` →
`modules/nsf_hifigan/nvSTFT.STFT`），再用**同一个 librosa mel 滤波器组**积分，
因此构造结果与训练 mel 处于同一空间、同一量纲。

---

## 2. 模块结构

| 模块 | 文件 | 职责 |
|---|---|---|
| `MelProjection` | `modules/initial_mel/mel_basis.py` | 与 nvSTFT 完全一致的 mel 基；谱线渲染（谐波→FFT bin，Hann 主瓣核）；mel 积分；包络抽样 |
| `PhonemeTypeTable` | `modules/initial_mel/phoneme_types.py` | 音素类型（元音/浊辅音/清辅音/静音/AP）与构造权重；opencpop 音素分类表 |
| `HarmonicPlacer` | `modules/initial_mel/harmonic_placement.py` | n=1..N 谐波放置；谐波滚降；**功率一致**幅度归一 |
| `FormantEnvelopeModel` | `modules/initial_mel/formant_envelope.py` | 每个韵母的 F1–F4 中心/带宽/增益（可学习、普通话先验初始化）；乘性谱包络；高频 shelf；轻量上下文网络 |
| `NoiseFiller` | `modules/initial_mel/noise_filler.py` | 白噪声场→FFT 幅度；功率一致标定；按音素类型/能量/breathiness 整形；可选数据驱动噪声模板 |
| `BoundarySmoother` | `modules/initial_mel/boundary_smoother.py` | 2–4 帧 Hann 软掩码交叉淡化；对数域能量连续性限制器；静音底噪混合 |
| `StructuredMelBuilder` | `modules/initial_mel/builder.py` | 编排以上模块，输出 log-mel；F0 微抖动；诊断输出 |
| 指标 | `modules/initial_mel/metrics.py` | mel L1/L2、分频带、谐波峰位对齐、harmonicity、谱平坦度、接缝、谐波存活率 |
| 音高工具 | `modules/initial_mel/pitch.py` | 由 f0 曲线估计 MIDI base pitch（得到 delta pitch） |
| 配置 | `modules/initial_mel/config.py` + `configs/structured_mel.yaml` | 所有构造参数的默认值与校验 |

---

## 3. 关键公式

### 3.1 谐波放置（元音/浊音分支）

对每个 voiced 帧，谐波频率 `f_n = n·F0(t)`（n = 1..N，Nyquist 截断）。
谐波权重：

```
w_n(t) = rolloff(n) · E(f_n, t)
rolloff(n) = 10^(rolloff_db_per_oct · log2(n) / 20)
```

其中 `E(f,t)` 是**乘性**共振峰包络（见 3.2）。幅度做**功率一致**归一：

```
A_n(t) = amp_h(t) · √2 · w_n(t) / ||w(t)||₂
```

`amp_h(t)` 是分配给谐波分支的 RMS 幅度（由能量曲线与谐波/噪声功率份额得到），
因此 `Σ_n A_n²/2 = amp_h²`，即**总功率与能量曲线一致**——这是"物理"标定，
而不是用经验增益去拟合 GT。

谱线渲染：对每条谱线用 Hann 主瓣宽度的核（`line_width_bins`，默认 2 bins）
散布到 FFT 网格，再 `mel_basis @ spec`。对幅度为 A 的实正弦，Hann 窗 STFT 的
峰值幅度为 `A·Σw/2`，代码中 `magnitude_scale` 即该系数（`mel_basis.hann_window_sum`）。

### 3.2 共振峰包络（乘性加权）

每个韵母一行可学习参数：`F_k`（Hz）、`BW_k`（Hz）、`g_k`（dB），k=1..4，
以普通话元音先验初始化（如 /a/ 的 F1≈850、F2≈1220、F3≈2810 Hz）。

```
resonator_db(f) = 10·log10( Σ_k 10^(g_k/10) · exp(-((f-F_k)/BW_k)²) )
E_db(f) = max(resonator_db(f), hf_shelf(f))     # 高频 shelf，避免 F4 以上塌陷
E_db   = E_db - max_f E_db                      # 每帧归一化到 0 dB
E(f)   = 10^(E_db/20)
```

包络**只以乘性方式**作用在谐波幅度（以及噪声谱）上，**绝不独立叠加共振峰能量**。
这保证谐波梳状结构在浅扩散后仍然存在，而不是被一个独立的共振峰层取代。

### 3.3 噪声分支

白噪声场（可选频域平滑）→ FFT 幅度，按音素类型/能量/`breathiness` 整形，
并做功率一致标定：RMS 为 σ 的白噪声，其每个 FFT bin 的期望幅度为
`1.2533·σ·noise_window_scale`；随机场是折叠正态（均值 0.7979），
所以乘性系数为 `1.2533/0.7979 = 1.5708`。

可选 `noise.template`：用数据集**清音帧**的平均 mel 谱反投影到 FFT 网格得到的
噪声谱形状（`eval_structmel.py --extract-noise-template`），使噪声填充与
DiffSinger 数据本身的噪声成分"同源"。

### 3.4 软掩码与边界

每个音素类型给出 `(harmonic, noise, silence)` 三个权重（元音≈(1, 0.001, 0)，
清辅音≈(0, 1, 0)，SP≈(0,0,1) …）。帧级掩码由 `mel2ph` 展开后，用
**2–4 帧对称 Hann 核**做时间平滑（`boundary.transition_frames`，强制奇数，
从而在元/辅、清/浊、AP/SP 边界形成交叉淡化）；随后在对数域用累积差分
限制器保证帧间能量步进不超过 `max_log_energy_step_db`（默认 2.5 dB）。
静音帧再与低能量底噪（`boundary.padding_log_mel`）混合。

### 3.5 F0 抖动

F0 直接使用声学模型收到的（含颤音/滑音/抖动的）f0 曲线，**不做平滑**；
额外叠加带限微抖动（`f0.jitter_cents`，默认 7 cents，低通截止由
`jitter_rate_hz` 控制，上限 `jitter_max_cents`），避免过于"电子"的恒定谐波梳。

---

## 4. 与 DiffSinger 的接入

### 4.1 开关

`configs/structured_mel.yaml`：

```yaml
initial_mel_source: aux_decoder   # aux_decoder | structured
structured_mel_args:
  enabled: true
  train_formant_model: false      # true: 训练共振峰模型；false: 全部冻结（纯物理构造）
lambda_structured_mel_loss: 0.2   # 仅在 train_formant_model: true 时生效
```

* `initial_mel_source = aux_decoder`：完全等价于上游 DiffSinger（默认，fallback）。
* `initial_mel_source = structured`：浅扩散的 `src_mel` 由 `StructuredMelBuilder`
  构造；辅助解码器仍然计算（保留 A/B 与 fallback）。
* 训练时若 `train_formant_model: false`，builder 的全部参数 `requires_grad=False`。

### 4.2 代码改动（最小侵入）

| 文件 | 改动 |
|---|---|
| `modules/toplevel.py` | `DiffSingerAcoustic` 增加 `initial_mel_source` 分支、builder 实例化、`ShallowDiffusionOutput.src_out`；训练时可选 structured mel 监督 |
| `training/acoustic_task.py` | 增加 `structured_mel_loss`；验证时输出 `structmel` 图与 `struct_*` 音频 |
| `inference/ds_acoustic.py` | `src_mel=` 覆盖开关；`forward_model_with_sources()` 返回 aux/src/diff；传入 base_pitch |
| `scripts/infer.py` | `--src-mel {aux_decoder,structured}` |
| 新增 | `modules/initial_mel/*`、`configs/structured_mel.yaml`、脚本与测试（见下） |

**未修改**：`modules/core/*`（扩散）、`modules/backbones/*`、`modules/nsf_hifigan/*`、
声码器、binarizer —— 符合"冻结扩散主干与声码器"的要求。

### 4.3 浅扩散步数 k 的映射

DiffSinger v2.4+ 使用 Rectified Flow，浅扩散深度为：

```
depth = 1 - T_start_infer
K_step_infer = round(depth * timesteps)
```

`scripts/infer.py --depth` 与 `scripts/sweep_shallow_steps.py` 都使用该 depth。
若使用 DDPM（`diffusion_type: ddpm`），保持 `K_step_infer` 语义，`T_start_infer` 同步更新。

---

## 5. 配置参考（`configs/structured_mel.yaml`）

完整键值见文件内注释，摘要：

| 键 | 含义 |
|---|---|
| `mel.log_floor / vmin / vmax` | log-e 下限（ln 1e-5 ≈ -11.5）与裁剪范围（与 `mel_vmin/mel_vmax` 一致） |
| `phoneme_types.type_weights` | 每种音素类型的 (harmonic, noise, silence) 权重 |
| `phoneme_types.overrides` | 按音素名覆盖类型 |
| `f0.jitter_cents / jitter_rate_hz / jitter_max_cents` | 微抖动参数 |
| `harmonic.num_harmonics` | 最大谐波次数 |
| `harmonic.rolloff_db_per_oct` | 声源谱斜率（radiated spectrum，默认 -6 dB/oct） |
| `harmonic.normalize_power` | 功率一致归一（物理标定，默认开） |
| `harmonic.line_width_bins` | 谱线展布核宽度（FFT bins） |
| `formant.num_formants` | 共振峰个数（默认 4） |
| `formant.envelope_floor_db` | 包络动态范围下限 |
| `formant.hf_shelf_db / hf_shelf_start_hz` | 高频 shelf（避免"空洞/发闷"） |
| `noise.power_consistent` | 噪声 STFT 功率一致标定 |
| `noise.template` | 可选数据驱动噪声模板（*.npy） |
| `energy.source` | `variance`（用能量曲线）或 `phoneme_prior`（无能量时回退） |
| `boundary.transition_frames` | 交叉淡化帧数，约束在 [2, 4] |
| `boundary.max_log_energy_step_db` | 帧间能量步进上限 |
| `postprocess.output_gain_db` | 全局增益标定（校正整体电平） |
| `postprocess.edge_fade_frames` | 首尾淡入淡出帧数 |

---

## 6. 工作流

### 6.1 环境

```powershell
# Python 3.13 + torch 2.13-cpu 环境已位于 .venv（system-site-packages）
.\.venv\Scripts\python -m pip install -r requirements.txt
# 注意：DiffSinger 的 DSUtilities 依赖 Lightning 2.3.x 内部 API
.\.venv\Scripts\python -m pip install "lightning==2.3.3"
```

Checkpoint（vocoder / rmvpe）已放在 `checkpoints/`；GitHub 直连不可用时使用镜像
`https://ghfast.top/https://github.com/...`。

> 本机网络会屏蔽 `github.com` 的 git smart HTTP（但 `api.github.com` 可用），因此
> 仓库推送使用 `scripts/push_via_api.py`（Git Data REST API，自动适配远端 SHA-256
> 对象格式，只上传变化的 blob）。

### 6.2 数据（opencpop）

```powershell
# 200 训练 + 100 验证（验证集取官方 test split 前 100 句），并生成实验配置
.\.venv\Scripts\python scripts/prepare_opencpop.py --num-train 200 --num-valid 100 \
    --raw-name raw_local --emit-config configs/generated/opencpop_local.yaml \
    --base-config configs/cpu_smoke.yaml

# binarize（mel/f0/energy 用 DiffSinger 自己的提取器）
.\.venv\Scripts\python scripts/binarize.py --config configs/generated/opencpop_local.yaml
```

> 说明：你提供的 `textgrids.zip` / `wavs.zip` 是**加密 zip**（100 首全长歌曲 + 全长
> TextGrid，需要密码），脚本无法读取；本仓库使用本机已解压的 opencpop 官方分句数据
> （`D:\opencpop`，含 `transcriptions.txt` 的音素级时长）。若提供密码，可扩展
> `prepare_opencpop.py` 的 textgrid 对齐模式。

### 6.3 训练

```powershell
# stage 1：正常训练（包含 aux decoder + diffusion）
.\.venv\Scripts\python scripts/train.py --config configs/generated/opencpop_local.yaml \
    --exp_name opencpop_structmel_cpu

# stage 2：冻结扩散主干/aux decoder/编码器，只训练 StructuredMelBuilder 的共振峰模型
#   编辑 configs/structured_mel_finetune.yaml 里的 finetune_ckpt_path
.\.venv\Scripts\python scripts/train.py --config configs/structured_mel_finetune.yaml \
    --exp_name structmel_stage2 --reset
```

`configs/structured_mel_finetune.yaml` 中：

```yaml
initial_mel_source: structured
structured_mel_args:
  train_formant_model: true
freezing_enabled: true
frozen_params: [model.fs2, model.diffusion, model.aux_decoder]
```

### 6.4 验证脚本

```powershell
# (a) builder 级验证：结构化梅尔 vs GT 梅尔（无需扩散模型）
.\.venv\Scripts\python scripts/eval_structmel.py \
    --config configs/generated/opencpop_local.yaml --num-utts 100 --vocode \
    --out-dir reports/structmel_eval

# (b) A/B：aux_decoder vs structured 作为浅扩散起点（同一 checkpoint、同一 GT 条件）
.\.venv\Scripts\python scripts/compare_initial_mel.py \
    --config configs/generated/opencpop_local.yaml --exp opencpop_structmel_cpu \
    --num-utts 30 --depth 0.4 --steps 8 --vocode \
    --out-dir reports/ab_aux_vs_structured

# (c) 浅扩散步数 k 网格搜索（不同 initial mel source 重新标定 k）
.\.venv\Scripts\python scripts/sweep_shallow_steps.py \
    --config configs/generated/opencpop_local.yaml --exp opencpop_structmel_cpu \
    --num-utts 12 --depth-grid 0.1,0.2,0.3,0.4,0.5,0.6 --steps-grid 8 \
    --vocode --out-dir reports/k_sweep

# (d) 听感 demo：同一模型、同一 GT 条件下合成 GT/aux/structured/structured_tuned 四段音频
.\.venv\Scripts\python scripts/synthesize_demo.py \
    --config configs/generated/opencpop_local.yaml --exp opencpop_structmel_cpu --ckpt 2000 \
    --num-utts 3 --steps 16 --depth 0.4 \
    --sources gt,aux_decoder,structured,structured_tuned \
    --builder-exp structmel_stage2_cpu --builder-ckpt 200 \
    --out-dir reports/listen_demo
```

产物：
* `reports/structmel_eval/`：`summary.json`、`per_utterance.csv`、mel/曲线图、`audio/{gt,struct}-*.wav`
* `reports/ab_aux_vs_structured/`：`summary.json`、`per_utterance.csv`、`audio/<source>/*.wav`、mel 图
* `reports/k_sweep/`：`report.md`、`report.json`、`grid.csv`、`recommended_overlay.yaml`、按 depth 的音频

### 6.5 单元测试

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

31 个测试，覆盖：

1. `test_harmonic_placement.py`：谐波峰位与 F0 对齐（谱线 bin、mel 峰位、GT 对照）；
2. `test_formant_envelope.py`：共振峰包络峰位/乘性加权/元音频谱形状/不同元音差异；
3. `test_boundary_smoother.py`：元辅边界软掩码交叉淡化、无能量跳变、2–4 帧可配、能量限幅器；
4. `test_interface.py`：输出维度/dtype/确定性、与 nvSTFT 相同的 mel 基、纯音 mel 投影一致性、
   padding 掩码、落在扩散归一化范围内、以及"不做波形合成"的静态检查。

---

## 7. 客观指标说明

| 指标 | 含义 | 期望 |
|---|---|---|
| `mel_l1/l2` | 与 GT mel 的 L1/L2 | 越小越好（结构化谱无学习先验，通常高于训练的 aux decoder） |
| `band_l1 / *_bias` | 分频带误差/电平偏差 | 反映频响平衡 |
| `align_error_bins / align_hit_rate` | mel 域谐波峰与 n·F0 的偏差/命中率 | 应接近 GT 的水平 |
| `harmonicity` | 谐波峰 vs 谐波间谷的平均对比(dB) | 反映"谐波是否清楚"，过低=发闷/电子味 |
| `flatness` | 线性 mel 能量谱平坦度 | 越低越"有音高感"，过高=噪声感 |
| `energy continuity` | 排除首尾淡入后的帧能量步进 | 无接缝毛刺 |
| `harmonic_survival` | 扩散后 harmonicity 相对 GT 的恢复比例 | 1=达到 GT，0=谐波被吃掉 |

---

## 8. 已实现的验证结果（本机 CPU，2026-12）

数据：200 训练 + 100 验证（opencpop 官方分句数据，44.1 kHz）。
声码器：`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`。

### 8.1 builder 级验证（100 句，无扩散模型）

详见 `reports/structmel_eval/summary.json`（另含 `per_utterance.csv`、mel 对比图、
`audio/gt-*.wav` 与 `audio/struct-*.wav`）。

| 指标 | 结构化梅尔 | 真实 GT 梅尔 |
|---|---|---|
| mel L1（log-e） | **1.415** | – |
| mel L2 | 1.808 | – |
| 电平偏差 | −0.06（已用 `output_gain_db: 7.7` 标定） | – |
| 谱包络相关系数（mean / median） | **0.665 / 0.660** | – |
| 谐波峰命中率（±1 mel bin） | **0.860** | 0.837 |
| 谐波峰平均误差 | 0.66 mel bin | 0.51 mel bin |
| harmonicity（谐波峰-谷对比） | 2.50 dB | 2.04 dB |
| 谱平坦度 | **0.2556** | 0.2575 |
| 帧能量步进 p95 | 1.26 | 0.78 |

结论：结构化梅尔的**电平、谐波位置、谱平坦度与真实梅尔一致**（平坦度几乎重合），
共振峰/高频结构合理；帧能量步进偏大，主要来自噪声帧本身的随机起伏（噪声分支的
标定已用"白噪声 STFT→mel"验证到 ±0.03 以内），在软掩码 2–4 帧交叉淡化下元辅边界
的连续性由单元测试保证。

### 8.2 stage-2：冻结扩散主干，只训练共振峰模型

`configs/structured_mel_finetune.yaml` + `scripts/train.py`（从 stage-1 的 ckpt 2000 继续，
200 步，AdamW，`frozen_params: [model.fs2, model.diffusion, model.aux_decoder]`）。

对齐验证（stage-2 前后对比：stage-2 的 checkpoint 与原 ckpt 差异**恰好只包含**
`structured_mel_builder.formant.*` 的 7 个张量，其余 128 个张量逐位相同，全部有限）：

| 指标（100 句） | stage-1 builder | stage-2 只训练 formant 后 |
|---|---|---|
| mel L1 | 1.415 | **1.364** |
| 谱包络相关系数（mean） | 0.665 | **0.722** |
| harmonicity（GT 2.04 dB） | 2.50 dB | **2.24 dB** |
| 谱平坦度（GT 0.2575） | 0.2556 | **0.2532** |
| 谐波峰命中率（GT 0.837） | 0.861 | 0.854 |

即"冻结主干 + 只训练 builder"这条路径确实能改进初始梅尔的谱包络（详见
`reports/structmel_eval_stage2/summary.json`）。

### 8.3 A/B：aux_decoder vs structured（ckpt=2000, depth=0.4）

`reports/ab_aux_vs_structured/`（20 句，Euler 8 步，GT F0/时长/能量固定；
`structured_tuned` 使用 stage-2 训练后的共振峰模型）。

| 指标 | aux_decoder | structured | structured_tuned |
|---|---|---|---|
| 初始源 mel L1 | **0.841** | 1.457 | 1.461 |
| 初始源 harmonicity | 0.50 dB | **1.03 dB** | 0.88 dB |
| 扩散后 mel L1 | **0.913** | 1.124 | 1.133 |
| 扩散后 harmonicity | 0.52 dB | **1.05 dB** | 0.96 dB |
| GT harmonicity | 1.97 dB | 1.97 dB | 1.97 dB |
| 谐波存活率 | 0.014 | 0.020 | **0.074** |
| 扩散后谱平坦度 | **0.317** | 0.390 | 0.385 |
| 接缝步进 | **0.426** | 0.736 | 0.735 |

结论（**该 checkpoint 仅为 2000 步 tiny 模型，只用于验证管线与指标**）：
结构化起点在扩散后保留**更强的谐波结构**（harmonicity/survival 更高），stage-2 微调后
谐波存活率进一步提升到 aux 的 5 倍；但 mel L1 与接缝指标不如已与 GT 对齐的辅助解码器。
正式结论需在 GPU 上训练到收敛后复跑。

### 8.4 浅扩散步数 k（depth）网格搜索（ckpt=2000）

`reports/k_sweep/report.md`（10 句，depth ∈ {0.1..0.5}，8 步 Euler，`depth = 1 - T_start_infer`）。

| depth | aux mel L1 | aux 存活率 | struct mel L1 | struct 存活率 |
|---|---|---|---|---|
| 0.10 | **0.885** | −0.001 | 1.399 | −0.034 |
| 0.20 | 0.902 | 0.003 | 1.309 | −0.009 |
| 0.30 | 0.920 | 0.007 | 1.220 | 0.026 |
| 0.40 | 0.930 | 0.010 | 1.130 | **0.035** |
| 0.50 | 0.947 | 0.014 | **1.057** | 0.012 |

结论：两种起点的最优 k 不同——aux 起点偏好**浅** k（knee=0.10），结构化起点偏好
**更深**的 k（knee=0.50，L1 随 depth 单调下降），谐波存活率在 0.4 达峰。这正是需要为
`initial_mel_source = structured` **重新标定 k** 的原因；`sweep_shallow_steps.py` 会输出
`recommended_overlay.yaml` 供直接覆盖配置。该结果同样受 tiny checkpoint 限制。

### 8.5 CPU 冒烟训练

约 0.68 step/s（tiny config，200 句，batch ≈ 6–8 句），2000 steps ≈ 50 分钟。
**音质不代表正式训练结果**；正式实验请用 `configs/opencpop_acoustic.yaml`（GPU，≥100k steps）。
冻结主干的 stage-2 配置见 `configs/structured_mel_finetune.yaml`。

### 8.6 数值稳定性问题与修复（已覆盖单元测试）

训练/调试过程中发现并修复了三个真实缺陷，均已有回归测试：

1. `mel2ph` 在 DiffSinger 中是**音素位置（1..N_ph）**而不是 token id；builder 之前直接把它
   当 token id 用，导致音素类型/共振峰查表错位（修好后 builder 级 mel L1 从 2.4 降到 1.4）。
2. 数字静音帧的能量为 `-inf`（`log(rms=0)`），与 padding 帧相乘产生 `0 * inf = nan`
   → 训练时 formant 参数变成 NaN。现在能量曲线先做 `nan_to_num`，掩码用 `torch.where`
   而不是乘法。
3. `torch.sqrt(x).clamp(min=eps)` 在 `x=0` 处梯度为 `inf`，被 clamp 的零梯度乘出 NaN；
   改为 `torch.sqrt(x.clamp(min=eps))`（silent/padding 帧的谐波归一化）。

另外 Muon 优化器（fp16 Gram Newton-Schulz）对小矩阵不稳定，`get_params_for_muon` 现在把
`numel < 4096` 的矩阵交给 AdamW；stage-2 配置也改用 AdamW。

## 9. 局限与后续

1. 本机无 CUDA（torch 2.13.0+cpu），无法完成正式训练；A/B 的"主观听感"需要在 GPU/云端
   用正式 checkpoint 复跑 `compare_initial_mel.py` 与 `sweep_shallow_steps.py`。
2. 共振峰模型目前以"每韵母一张表 + 上下文小网络"实现；`train_formant_model: true` 的
   stage-2 训练可进一步提升包络精度（loss：normalized mel L1，见 8.2）。
3. 目前默认使用 Ground-Truth F0/energy 做 builder 级验证与 A/B（受控对比）；端到端推理时
   energy 来自方差模型、delta pitch 由 `estimate_base_pitch_from_f0` 估计。
4. 噪声模板（`--extract-noise-template`）在本次数据上未带来改善，默认关闭；可用自己的
   数据重试。
5. 结构化梅尔的帧能量步进 p95（1.26）仍高于 GT（0.78），噪声帧的逐帧随机性是主因；
   如需进一步压低可加大 `noise.smooth_bins` 或 `boundary.transition_frames`，但会牺牲
   音节内噪声细节。

