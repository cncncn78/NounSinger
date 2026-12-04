# 验证报告索引（structured mel 原型）

本目录是 `scripts/` 下验证脚本在本机 CPU 上的实际输出（2026-12，opencpop 200 train / 100 valid）。
音频文件（`**/audio/*.wav`）未纳入版本库，可通过脚本重新生成。

| 目录 | 脚本 | 内容 |
|---|---|---|
| `structmel_eval/` | `scripts/eval_structmel.py` | 结构化梅尔 vs GT 梅尔（100 句）：`summary.json`、`per_utterance.csv`、mel/能量曲线图 |
| `ab_aux_vs_structured/` | `scripts/compare_initial_mel.py` | aux_decoder vs structured 作为浅扩散起点（20 句，ckpt=1500，depth=0.4）：`summary.json`、`per_utterance.csv`、mel 图 |
| `k_sweep/` | `scripts/sweep_shallow_steps.py` | 浅扩散深度 k 网格搜索（depth 0.1–0.5 × 2 起点 × 10 句）：`report.md`、`grid.csv`、`recommended_overlay.yaml` |

复现命令（详见 `docs/StructuredMel.md` 第 6 节）：

```powershell
.\.venv\Scripts\python scripts/eval_structmel.py --config configs/generated/opencpop_local.yaml `
    --num-utts 100 --vocode --out-dir reports/structmel_eval
.\.venv\Scripts\python scripts/compare_initial_mel.py --config configs/generated/opencpop_local.yaml `
    --exp opencpop_structmel_cpu --ckpt 1500 --num-utts 20 --depth 0.4 --steps 8 `
    --vocode --out-dir reports/ab_aux_vs_structured
.\.venv\Scripts\python scripts/sweep_shallow_steps.py --config configs/generated/opencpop_local.yaml `
    --exp opencpop_structmel_cpu --ckpt 1500 --num-utts 10 `
    --depth-grid 0.1,0.2,0.3,0.4,0.5 --steps-grid 8 --out-dir reports/k_sweep
```

> 注意：A/B 与 k-sweep 使用的是本机 CPU 上训练的 tiny 模型（约 1500 步），
> 只用于验证**管线与指标**，不代表正式训练后的音质结论。
