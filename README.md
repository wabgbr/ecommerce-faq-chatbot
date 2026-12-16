# 电商客服 FAQ 自动问答（课程大作业）

基于检索的电商客服常见问题自动应答系统：给定用户问题，从标准问答库中检索最匹配的客服回复。
最终系统：TF-IDF 粗召回 top-50 + 交叉编码器精排（方法演进过程见报告第 4 节）。

## 目录结构（src 各包对应报告章节）

```
data/raw/          原始数据（购买数据集，不随仓库分发）
data/processed/    预处理产物（随仓库分发：标准库/训练对/查询集/hard 集/CE 训练数据）
src/               全部代码（Python 包，运行方式见"复现步骤"）
  data/             第 2 节 数据与预处理
    preprocess.py        清洗→去重→同义增强→70/15/15 切分
    mine_hard.py         hard 测试集挖掘（自然同义改写 + 易混淆问题）
    mine_hard_neg_per_query.py  逐查询硬负样本挖掘
    augment_synonym.py   同义词替换增强
    export_corpus.py     导出 SimCSE 预训练语料
    prep_ce_data.py      交叉编码器训练数据（正例 + TF-IDF 强负样本）
  baselines/        第 4 节 词法基线
    baseline_tfidf.py     TF-IDF 字符 n-gram 检索
    baseline_w2v.py       word2vec 句向量检索（词级/字符级，mean/SIF）
    fusion_baseline.py    TF-IDF 与 word2vec 分数融合
  dual_tower/       第 4 节 BERT 双塔（对比学习）
    train_dual_tower.py   双塔对比学习（批内负 + 挖掘硬负）
    pretrain_simcse.py    SimCSE 无监督预训练
  cross_encoder/    第 3 节 最终模型
    train_cross_encoder.py  交叉编码器精排（含 --eval-only 评估）
  eval/             第 5 节 评估与误差分析
    utils.py              评估指标（Recall@k / MRR / Acc@1）
    eval_final.py         统一双口径（严格/语义）评估
    eval_two_stage.py     双塔两阶段评估
    eval_fusion_dual.py   双塔 + TF-IDF 融合实验
    eval_fusion_ce.py     CE + TF-IDF 融合实验
    diag_near_gold.py     语义口径诊断（gold 近似重复条目）
    diag_answer_sim_baseline.py  答案相似度随机基线
    error_analysis.py     误差分析（四类胜负 + 改写距离分段）
  tools/            报告工具
    make_figures.py       报告图表（图 3~5：训练曲线/主结果/误差分段；图 1/2 为手绘，直接放入 results/figures/）
    md_to_docx.py         Markdown → Word（改报告只改 md，再重跑本脚本）
  demo.py           第 6 节 Gradio 网页问答界面（--system ce / dual）
models/            训练产物（不随仓库分发，原因与再生成方式见"数据与模型说明"）
results/           各模型指标 json + figures/ 图表
docs/              大作业报告（md 源 + docx 生成物）
```

## 环境

- Python 3.12：torch（CPU）/ transformers / sklearn / matplotlib / gradio（双塔、交叉编码器、评估、demo）
- Python 3.8：gensim / jieba（word2vec 基线等数据脚本）
- 模型下载走 hf-mirror 镜像（脚本内置），pip 建议用国内镜像：
  `pip install torch transformers gradio -i https://pypi.mirrors.ustc.edu.cn/simple`

## 复现步骤（项目根目录执行）

> 第 1、2 步需要原始数据（不随仓库分发，见"数据与模型说明"）；
> 第 3 步起只需仓库内的 data/processed/，克隆即可执行。

```bash
# 1. 预处理（原始 Excel 问答对 → 标准库 + 增强训练对 + 三套查询集）【需自备原始数据】
py -3.12 -m src.data.preprocess --input data/raw/网店客服回复数据集.xlsx --format excel --max-bank 3000

# 2. hard 测试集挖掘（自然改写查询 + 硬正/负样本）【需自备原始数据】
py -3.12 -m src.data.mine_hard --input data/raw/网店客服回复数据集.xlsx --bank data/processed/faq_bank.jsonl

# 3. 三个词法基线（word2vec/融合需 Python 3.8；产物 models/w2v_*.model）
py -3.12 -m src.baselines.baseline_tfidf
py -3.8  -m src.baselines.baseline_w2v           # 词级；--token char 为字符级
py -3.8  -m src.baselines.fusion_baseline

# 4. 双塔（对比模型；SimCSE 预训练 3 轮 + 微调 12 轮，CPU 数小时）
py -3.12 -m src.dual_tower.pretrain_simcse       # → models/rbt6_simcse.pt
py -3.12 -m src.dual_tower.train_dual_tower --init-checkpoint models/rbt6_simcse.pt

# 5. 交叉编码器（最终系统：TF-IDF 召回 top-50 + CE 精排；CPU 单轮约 52 分钟，
#    训练历史显示 epoch 1 即最优，valid 早停自动选中）
py -3.8  -m src.data.prep_ce_data
py -3.12 -m src.cross_encoder.train_cross_encoder --epochs 5 --batch-size 32
py -3.12 -m src.cross_encoder.train_cross_encoder --eval-only   # 评估已存 checkpoint

# 6. 评估 / 误差分析 / 图表
py -3.12 -m src.eval.eval_final --ckpt models/dual_tower_best_v3.pt --out final_eval_v3.json
py -3.12 -m src.eval.error_analysis
py -3.12 -m src.tools.make_figures

# 7. Demo（先训练出 models/cross_encoder_best.pt；系统实际运行效果见报告第 6 节演示视频）
py -3.12 -m src.demo --system ce
```

## 数据与模型说明

- **主数据**（data/raw/）：网店客服回复数据集，24559 条问答对（商业购买，**不随仓库分发**）。
  发布方声明来自公开互联网、可能有重复，预处理中已筛选校对。
- **处理产物**（data/processed/）：清洗、切分、增强与 hard 挖掘的全部产物**随仓库分发**，
  克隆后即可从上述第 3 步（词法基线）开始完整复现训练与评估；仅重跑第 1、2 步
  （预处理与 hard 挖掘）需自备原始数据（同名 Excel 放入 data/raw/）。
- **训练模型**（models/）：**不随仓库分发**——单个 checkpoint 约 228MB，超过代码托管平台
  的单文件大小限制，且均可按上述命令重新训练（最终系统单轮约 52 分钟、epoch 1 即最优；
  word2vec 模型分钟级）。所有实验数字已落盘于 results/*.json 随仓库分发，可直接核对。

## 主要结果（hard 测试集，220 条自然改写查询）

模板改写测试集（valid/test）上各方法 Recall@1 均 ≥ 0.94，无区分度；hard 集为区分依据。
严格口径 = 命中精确 gold 条目；语义口径 = 命中答案相似度 ≥ 0.30 的等价条目（更公平）。

**严格口径：**

| 方法 | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| TF-IDF（字符 1~3-gram） | 0.177 | 0.718 | 0.402 |
| word2vec 词级平均 | 0.150 | 0.536 | 0.320 |
| word2vec 字符级平均 | 0.177 | 0.514 | 0.349 |
| TF-IDF + word2vec 融合 | 0.177 | 0.727 | 0.404 |
| BERT 双塔 v3（SimCSE 初始化） | 0.182 | 0.659 | 0.384 |
| **交叉编码器精排（本工作）** | **0.209** | 0.605 | 0.381 |

**语义口径：**

| 方法 | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| TF-IDF（字符 1~3-gram） | 0.327 | 0.836 | 0.533 |
| word2vec 字符级平均 | 0.336 | 0.718 | 0.518 |
| TF-IDF + word2vec 融合 | 0.327 | 0.841 | 0.537 |
| BERT 双塔 v3（SimCSE 初始化） | 0.341 | 0.809 | 0.542 |
| **交叉编码器精排（本工作）** | **0.377** | **0.759** | **0.542** |

交叉编码器在语义口径 Recall@1 上比最强词法基线高 15%，在严格口径 Recall@1 上高 18%；
误差分析显示改写距离越远（字面重合越低），交叉编码器相对 TF-IDF 的优势越大（见 results/figures/）。
