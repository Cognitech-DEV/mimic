# Mimic 第一期复盘 + 第二期策划 (2026-12-24)

Phase 1 ran 2026-12-22 evening to 2026-12-24 morning (~1.5 days):
open-source Android perception app + research project, from GNM
evaluation to a shipped debug APK on Kiji's Fold8. This document is
the phase-1 retrospective (what works / what does not, with numbers)
and the phase-2 plan. Evidence: `results/experiment-matrix/`
(matrix.csv, pair reports), `results/cross-corpus/`,
`results/shipped-weights/`, `results/DECISIONS.md`.

## 一句话结论

架构和研究纪律成立，精度不成立：双数目标（dev ≥80% 且
validation gap ≤15pt）只达成 gap 一半。真实水平是
dev 74.2 / val 69.1（研究最优，含不可分发权重），
shipped APK 内许可干净权重 val 60.0（face-only）。
80% 从未在独立数据上成立过——pair3 的 dev 80.6 对应 val 39.0，
是单语料过拟合，不是精度。

## 什么可以（已验证成立，带证据）

### 架构
- **感知底座双后端**：L1 `FacePerceptionSource` /
  `AudioPerceptionSource` + TimelineBuffer，MediaPipe 默认
  （478 点 + 52 blendshape，28.5ms/frame CPU）、GNM GLR 可选
  （729 点 + 不确定度）。后端可换已被两个真实实现验证，
  不是纸面抽象。
- **L1/L2/L3 分层**（docs/api-layers.md，14 个 L2 信号）：
  L2 语义特征单独 val 62.6%，blendshape+L2 比 blendshape
  val +2.8pt——语义层跨域迁移性得到实测支持。
- **时间戳/同步设计落地**：SignalTiming（capture 区间与
  produced 分离）、ns TimelineBuffer、AlignmentReport、
  skew 超限降置信走 dropout。审计发现的系统性偏移
  （回调时间冒充曝光时间）已修。
- **Overlay 六模式**（Landmarks/等高线/Voronoi 脸边界裁剪/
  应变/对称/视线）下拉切换，懒计算，默认集成本预算 <2ms/帧；
  UI 四屏（Live/Benchmark/Calibrate/Settings）已进 APK。

### 研究方法
- **双数目标纪律救了项目**：若只看 dev，pair3 80.6% 就会
  被当成达成；独立验证揭穿 val 39.0 / gap -41.6pt。
  此后所有结论 dev+val 双报、fusion 三数（face/audio/fused）
  强制、验证演员逐轮消费不复用。
- **多语料训练治 gap**：pair4 训练池 RAVDESS 480 +
  CREMA-D 1217，gap -41.6 → -5.1pt，val 39.0 → 69.1；
  音频 val 24.4 → 53.0，证明音频塌缩是训练数据问题
  不是特征问题。这是第一期最有效的单项干预。
- **Fusion 框架**：log-linear late fusion、face 3s / audio 4s
  VAD 对齐窗口、reliability 调制。每一组 fusion 都显著
  高于单模态（pair4: face 59.7 / audio 53.0 / fused 69.1 val）。
- **校准机制**：per-actor neutral 校准对 GB 必需
  （raw 53.1 → cal 66.7 face dev），修复跨语料 NEUTRAL
  0% 塌缩（→98% recall）。音频 per-speaker 归一化
  dev +8.1pt。
- **负结果归档**：ROI 紧裁剪（E1，分布偏移）、keyframe
  选择（E2，被便宜路径支配）、full dynamics 3447d
  （n=480 特征选择选噪声，fused 57.5）、shape-only 音频
  （43.3）、int8 量化（偏差均值 1.26px 不可用）——
  每个都有机制解释，不会重踩。
- **实验矩阵 + Lean 4 簿记验证 + 学术/工程成对决策**：
  采纳只在 pair 两边都完成后决定，避免单边最优误判
  （T2 时 blendshape 曾看似支配 GNM，pair4 排序反转）。

### 工程
- **fp16 量化**：GLR 33.4→16.8MB，偏差均值 0.03px，
  可用；**XNNPACK ~4×** median latency（桌面比率）；
  solver warm start 14.1→3.4ms/frame 无精度损失。
- **GLR→expression solver**：ALS 相似变换 + ridge，
  reproj 10.7px RAVDESS / 5.7px CREMA-D；表情特征 dev
  优于 blendshape（FEAR 28/64 vs 1/64 @3 frames）。
- **Benchmark 模式进 app**：fp16 CPU-XNNPACK / GPU 两路、
  sustained fps、热节流 bucket、≥10fps 判定、logcat FINAL。
- **许可干净 shipped 权重**：CREMA-D-only logreg 进 APK，
  ODbL 署名进 NOTICE；新鲜演员 1021–1025 零调参
  **val 60.0%**（246/410，face-only），与研究最优差 -9.1pt
  （含 face-only vs fusion、blendshape vs GNM、410 vs
  多语料三重差异，非配对比较）。

## 什么不行（未达/失败，带根因）

1. **80% 双数目标未达**：dev 74.2 / val 69.1，gap -5.1pt
   达标、dev 差 5.8pt。根因：目标最初定在单语料 dev 上，
   真实约束是跨域泛化；多语料治了 gap 同时拉低 dev
   （CREMA-D 池 1217 vs RAVDESS 480，分类器被拉离
   RAVDESS 签名；dev 定义也变了，与 80.6 不可直接比）。
2. **简单模型天花板**：手工特征（mean+peak 统计量）+
   GB/logreg，训练数据千级 clips。时序动态被压扁成
   统计量，音频无预训练表示。当前组合上限约 70% val，
   不是调参能突破的。
3. **RAVDESS 权重不可分发**：CC BY-NC-SA，SA 与 Apache 2.0
   冲突。研究最优配置（含 RAVDESS 训练）只能自用，
   shipped 必须用干净数据重训，代价 -9.1pt。
   第一期立项时未把数据许可当作选型约束，晚发现。
4. **GLR 真机 fps 未测**：桌面 ~92ms/frame、XNNPACK 比率
   4× 都不能外推手机。GNM 现在是 val 精度领先者
   （69.1 vs 61.6），但默认路径仍是 MediaPipe，
   因为 ≥10fps sustained 门没有真机证据。Benchmark
   已就绪，判定欠 Kiji Fold8 两路各 ≥3 分钟。
5. **fp16 资产缺口**：shipped APK 只有 glr_fp32
   （pop-os 构建缺 flatbuffers，fp16 生成未产出），
   GLR 路径运行时 fallback fp32，更慢。构建环境
   依赖未锁定是根因。
6. **FEAR 绑定类**：pair4 val FEAR 33/69 最低；
   shipped 权重 NEUTRAL 18/60（30%）最弱、ANGRY 41%。
   FEAR/SAD 面部签名跨语料迁移最差，音频也救不全。
7. **校准未进 app**：per-actor neutral 校准只在 harness
   验证，app 内 Calibrate 屏是 UI，校准逻辑未接
   分类器；shipped 权重无校准、无 learned 音频/fusion，
   语音仍规则占位。研究配置与 shipped 配置差距
   不只是权重来源。
8. **CI 额度**：GitHub Actions hosted 分钟耗尽，
   已切 local runner / 本地构建；Gradle wrapper jar
   未提交、Actions 未 pin SHA、release 签名未定，
   仓库卫生欠账。
9. **Acted 语料上限**：RAVDESS/CREMA-D 都是演员表演，
   val 69.1 是相对基线不是真实世界精度；自发情绪
   分布未测，paper 写作时必须明示。

## 第二期策划

### 目标重定（建议 Kiji 确认）
- 主目标改为 **许可干净配置的 val 精度**（shipped 能用的
  才算数）：val ≥75%（新鲜演员、零调参、fusion 三数），
  gap ≤10pt；dev 降为参考数，不再单独设 80 门。
  理由：dev 80 已被证明可被单语料过拟合刷出，
  val 才是产品真实水平。
- 速度门不变：GLR sustained ≥10fps 中端机，
  否则 GNM 保持研究路径/keyframe-only。

### 数据（最高杠杆，第一优先）
- CREMA-D 全量 91 演员（现只用 15 训练 + 15 消费验证）：
  训练池扩到 ~60 演员，验证轮换新鲜演员（1026 起），
  每轮预注册。预期：shipped 同类配置 val 60 → 65+，
  且权重全程许可干净。
- 第三干净语料评估（许可先行，立项即查 NC/SA）：
  候选须 ODbL/CC-BY/自采；自采小规模真实场景数据
  作为最终验证集（acted→spontaneous gap 测量）。
- RAVDESS 降级为开发/消融专用，永不进 shipped 权重；
  超参选择也尽量移出，避免灰色衍生。

### 模型 A/B（数据扩量后）
- 音频：emotion2vec+ base（~90M，int8 ~90MB）vs 现
  eGeMAPS 类特征，同一 val 协议 A/B；先测桌面精度
  增益再谈手机成本（延迟/体积/热）。
- 人脸时序：landmark/blendshape 序列小 transformer
  或 TCN vs mean+peak 统计量；数据量先行，
  n 不够时不上（3447d 塌缩教训）。
- FEAR 专项：特征（眉/眼睑 AU 动态）+ 数据加权，
  绑定类单独设门（FEAR recall ≥55% val）。
- 语料加权：找回 dev 不丢 val（pair4 遗留项），
  但优先级低于 val 主目标。

### 工程
- 真机 benchmark 执行（Fold8 两路 ≥3min）→ GNM
  默认/可选/keyframe 三选一判定。
- fp16 资产进构建（锁 flatbuffers 依赖，构建环境
  可复现）；solver Kotlin 移植；校准逻辑接分类器；
  learned 音频/fusion 权重 shipped（干净数据训练）。
- 仓库卫生：Gradle wrapper、Actions SHA pin、
  签名密钥保管、repo description 修正。

### 里程碑与实验对设计
| 对 | 学术 | 工程 | 出口标准 |
|---|---|---|---|
| P2-1 | CREMA-D 60 演员训练池，干净权重重训 | fp16 资产 + 真机 benchmark | val ≥65 干净配置；GLR fps 判定 |
| P2-2 | emotion2vec A/B + FEAR 专项 | 校准接分类器 + learned fusion shipped | 音频 val 增益量化；FEAR recall 门 |
| P2-3 | 时序模型 A/B（数据量达标后） | solver Kotlin 移植 / E7 增量窗口 | val ≥75 或证伪简单模型上限 |
| P2-4 | 自采真实场景验证集 | release 签名/分发 | acted→spontaneous gap 报告 |

每对延续纪律：fusion 三数、dev+val 双报、验证演员
新鲜轮换、负结果归档、pair 完成才决策、结果共享 Kiji。
成本预算：训练/提取走 pop-os（CI 优先查 load）或本机，
不用 GitHub hosted 分钟；模型体积预算 shipped ≤150MB，
默认路径帧成本 ≤30ms 中端机。

### 待 Kiji 决策
1. 目标重定（val ≥75 干净配置为主目标）是否批准
2. 自用版 APK（研究最优权重，private 不进 repo）要不要
3. Fold8 benchmark 两路结果（GNM 路径判定输入）
4. 第三语料/自采数据的投入意愿
