# VL-ZSReID 算法架构文档

> 版本：v0.1（算法端方案，待评审）
> 日期：2026-12-01
> 对应论文：*Zero-Shot Real-Time Pedestrian Re-Identification Services via Edge-to-Edge Cooperation*, IEEE TSC 2026
> 当前阶段：**只做算法端**——输入几路摄像头视频，输出实时跟踪 + 跨摄像头全局 ID + Dashboard；不做多站点控制面、边缘硬件部署、业务系统集成。

---

## 0. 文档目的与范围

### 0.1 目标

给定 N 路（先支持 2–8 路，架构不写死）摄像头视频，实现：

1. **单摄像头实时跟踪**：检测行人、分配局部 track ID、画出 bbox。
2. **跨摄像头全局身份关联**：同一个人在不同摄像头中出现时，分配同一个全局 ID（`P0001` 这类），并在 Dashboard 上实时显示。
3. **实时 Dashboard**：多路视频网格、跟踪框、局部/全局 ID、跨镜匹配事件、身份列表、延迟/吞吐指标。
4. **可复现的实验与评测**：回放模式、事件日志、路径连续率/延迟等指标。

### 0.2 本期范围（In Scope）

| 模块 | 内容 |
|---|---|
| 视频接入 | 文件/RTSP；多路并发；按时间戳回放；帧率控制 |
| 跟踪 | YOLO11n + ByteTrack；每路独立 tracker；crop 选择 |
| 快速身份特征 | CLIP 视觉编码（ViT-B/32 默认，L/14 可选） |
| VLM 语义增强 | Qwen2.5-VL-7B + ACG prompt；异步；caption 展示 |
| 多模态融合 | CLIP 文本 + 视觉；training-free 融合；Tier-2 特征 |
| 全局身份管理 | GIM：候选生成、拓扑/时间过滤、排他、阈值决策、生命周期 |
| 时空先验 | TCFG；逐相机边转移时间；可选拓扑图 |
| 检索 | FAISS；cosine + 时空核；top-k |
| Dashboard | 多路视频网格、bbox/ID 叠加、跨镜事件流、指标面板 |
| 评测 | 回放、路径连续率、handoff 延迟、false merge、FPS/延迟 |

### 0.3 非目标（Out of Scope，后续再做）

- 多站点控制面、Site Profile 管理、OTA、远程运维。
- 边缘硬件选型/量化部署/CHESS 多设备调度。
- Kafka/Milvus/MinIO 全栈；本期用 FAISS/SQLite/本地队列。
- 业务系统集成（VIP、动线、告警、CRM）。
- 目标域模型训练/微调；核心模型保持 zero-shot。
- 生产级高可用/容灾。

> 设计上保留接口，后续可平滑扩展；但本期不实现。

### 0.4 与论文的关系

论文是“固定校园 + 边缘集群”的系统实现。本期保留论文的算法核心，并针对“实时跨镜 ID 连续”增加工程层：

| 论文模块 | 本期实现 | 说明 |
|---|---|---|
| YOLO11-N + ByteTrack | ✅ 保留 | 检测/跟踪 |
| TID 轨迹级缓存 | ✅ 保留 + 扩展 | 局部 track 缓存；跨镜关联由 GIM 负责 |
| ACG（Qwen2.5-VL-7B） | ✅ 保留 | 异步慢路径；caption 展示 + Tier-2 特征 |
| CLIP 双塔 + 跨模态融合 | ✅ 保留（training-free 版） | 论文未给融合层权重细节，见 §3.7 |
| TCFG 时空编码 | ✅ 保留 + 扩展 | 全局先验 → 逐相机边先验；拓扑可选 |
| 向量库检索 | ✅ 用 FAISS 替代 Milvus | 单机够用；接口可换 |
| CHESS 调度 | ⏸ 暂缓 | 单机/多进程先不需要；接口保留 |
| Kafka/MinIO | ⏸ 暂缓 | 本期本地队列/文件缓存 |
| **新增：Fast path** | ✅ | CLIP 视觉先出 ID，不等 VLM |
| **新增：GIM** | ✅ | 跨摄像头全局 ID 关联/生命周期 |
| **新增：Topology Manager** | ✅ | 拓扑可选、可学习、可降级 |
| **新增：Dashboard** | ✅ | 实时看跟踪 + 跨镜匹配 |

---

## 1. 术语与数据模型

### 1.1 术语

| 术语 | 含义 |
|---|---|
| Camera | 一路摄像头，`camera_id` 唯一 |
| Local Track | 单摄像头 ByteTrack 轨迹，`(camera_id, track_id)` 唯一 |
| Tracklet | 一条局部轨迹的稳定片段；带最佳 crop、特征、时间范围 |
| Global ID | 跨摄像头身份，`P0001` 格式；由 GIM 分配 |
| Observation | 某时刻某轨迹的一次特征观测 |
| Tier-1 | 快速特征：CLIP 视觉 embedding |
| Tier-2 | 精细特征：ACG 文本 + 跨模态融合 embedding |
| TID | Tracking ID Discriminator：局部轨迹身份缓存 |
| GIM | Global Identity Manager：全局身份关联 |
| Topology | 相机图：节点=相机，边=可达性/转移时间/重叠 |
| Fast path | 不调 VLM，CLIP 视觉 + GIM 实时出 ID |
| Slow path | VLM ACG + 融合，异步精修 Tier-2 |

### 1.2 核心数据结构

```python
@dataclass
class CameraConfig:
    camera_id: str
    source: str                 # 文件路径 / RTSP URL
    fps: float | None = None    # 视频真实 FPS；None 自动探测
    resolution: tuple[int, int] | None = None
    location: tuple[float, float] | None = None   # 平面图坐标（可选）
    neighbors: list[str] = field(default_factory=list)

@dataclass
class Frame:
    camera_id: str
    frame_id: int
    timestamp: float            # 秒；优先用视频 PTS，回放可映射到 wall clock
    image: np.ndarray           # BGR

@dataclass
class Track:
    camera_id: str
    track_id: int               # ByteTrack 局部 ID
    state: Literal["active", "lost", "ended"]
    first_ts: float
    last_ts: float
    bbox: tuple[float, float, float, float]
    hits: int
    age: int
    global_id: str | None = None
    identity_state: Literal["new", "confirming", "confirmed"] = "new"

@dataclass
class Tracklet:
    camera_id: str
    track_id: int
    start_ts: float
    end_ts: float
    best_crop: np.ndarray | None
    quality: float
    tier1: np.ndarray | None    # CLIP 视觉特征，L2 normalize
    tier2: np.ndarray | None    # ACG 融合特征，L2 normalize
    caption: str | None = None

@dataclass
class IdentityRecord:
    global_id: str
    tier1: np.ndarray | None
    tier2: np.ndarray | None
    first_ts: float
    last_ts: float
    last_camera: str | None
    cameras_visited: list[str]
    active_tracks: dict[str, int]   # camera_id -> local track_id
    state: Literal["active", "lost"]
    confidence: float
    is_staff: bool = False
    caption: str | None = None

@dataclass
class MatchEvent:
    kind: Literal["assigned", "new", "confirming", "merged", "split", "lost"]
    ts: float
    camera_id: str
    track_id: int
    global_id: str | None
    score: float | None
    score_parts: dict[str, float]
    source: dict | None         # 候选来源：last_camera/last_ts
    latency_ms: float
```

### 1.3 事件输出（Dashboard 消费）

```json
{
  "type": "identity_assigned",
  "ts": 1764578531.123,
  "camera_id": "cam_02",
  "track_id": 17,
  "global_id": "P0007",
  "state": "confirmed",
  "score": 0.87,
  "score_parts": {"appearance": 0.91, "temporal": 0.98, "spatial": 0.95},
  "source": {"last_camera": "cam_01", "last_ts": 1764578529.4},
  "latency_ms": 180
}
```

---

## 2. 总体架构

### 2.1 架构图

```
摄像头视频 1..N（文件 / RTSP，时间同步）
        │
        ▼
┌─ Ingestor ────────────────────────────────────────────────┐
│ 解码、按时间戳回放、帧率控制、丢弃过期帧、时间基准映射     │
└──────────────────────────┬────────────────────────────────┘
                           │ Frame
                           ▼
┌─ Tracking Service（每路一个实例）─────────────────────────┐
│ YOLO11n（行人 class 0）→ ByteTrack → Track                 │
│ Crop Selector：best_after_k / quality score                │
│ TID：local track → (global_id, tier1) 缓存                 │
└───────────────┬──────────────────────────┬────────────────┘
                │ Tracklet/crop            │ 事件
                ▼                          │
┌─ Fast Path Embedding ────────────┐        │
│ CLIP Vision（B/32 默认，L/14 可选）│        │
│ → Tier-1 embedding (L2)          │        │
└───────────────┬──────────────────┘        │
                │                            │
                ▼                            │
┌─ Global Identity Manager（GIM）───────────┴────────────────┐
│ 1) 候选生成：FAISS top-K + 拓扑/时间过滤 + 排他            │
│ 2) 打分：cosine × κ_t × κ_s × overlap/state prior          │
│ 3) 决策：assign / confirming / new                         │
│ 4) 生命周期：active/lost/TTL；EMA 特征；merge/split        │
│ 5) Batch layer（可选）：每 W 秒 tracklet 级 Hungarian/ILP  │
└───────┬───────────────────────┬────────────────────────────┘
        │                       │
        │ global ID events      │ Tier-1 入库
        ▼                       ▼
┌─ Dashboard / API ──┐   ┌─ Vector Store（FAISS）────────────┐
│ 视频网格 + bbox/ID │   │ identity_id, tier1, tier2, meta   │
│ 跨镜事件流 + 指标  │   └───────────────────────────────────┘
└────────────────────┘            ▲
                                  │ Tier-2 更新
┌─ VLM Service（异步慢路径）───────┴────────────────────────┐
│ 队列 → Qwen2.5-VL-7B → ACG caption → CLIP Text           │
│ → Cross-Modal Fusion → Tier-2 embedding → GIM 精修       │
│ caption cache（按 crop hash）；不阻塞 fast path          │
└───────────────────────────────────────────────────────────┘
```

### 2.2 两条路径

| | Fast path | Slow path |
|---|---|---|
| 触发 | 新 local track 稳定后 | 每个新 track 异步入队 |
| 模型 | YOLO + ByteTrack + CLIP Vision | Qwen2.5-VL-7B + CLIP Text + Fusion |
| 延迟 | 0.2–0.8s（目标） | 1–3s（7B bf16，32GB GPU） |
| 作用 | **实时显示全局 ID** | 提升精度 + caption 可解释 |
| 阻塞 | 不阻塞 | 不阻塞 ID 显示 |
| 失败降级 | 只用 Tier-1 也能跑 | VLM 不可用时 ID 仍可用，只是精度下降 |

**关键原则：ID 显示不依赖 VLM。** VLM 只做异步精修和 caption；否则边缘/7B 延迟会让“人走过去 ID 不变”变成“走过去几秒才出 ID”。

### 2.3 组件职责

| 组件 | 职责 | 关键配置 |
|---|---|---|
| Ingestor | 多路视频读取、时间戳、回放/实时、丢帧 | fps、loop、speed |
| Tracking Service | 检测、跟踪、crop、TID | model、conf、crop_policy |
| Fast Embedder | CLIP 视觉编码、批处理 | model、device、batch |
| VLM Service | ACG、caption、Tier-2 | backend、model、prompt、cache |
| GIM | 全局 ID 关联、生命周期 | thresholds、TTL、candidate K |
| Topology Manager | 相机图、逐边时间先验、在线学习 | edges、auto_learn |
| Vector Store | Tier-1/Tier-2 索引、元数据过滤 | backend、dim |
| Dashboard/API | 视频、事件、指标、检索、人工 merge/split | port、display_fps、display_width |
| Orchestrator | 队列、背压、指标、配置 | queue sizes、device |

---

## 3. 算法模块

### 3.1 视频接入与时间基准

- 输入：视频文件（mp4/avi/mkv）或 RTSP；多路并发。
- 时间戳：
  - 文件：使用 PTS；若多路已同步，映射到统一 session 时间（`t = pts - session_start`）。
  - RTSP：使用 capture wall clock；要求 NTP/PTP 同步；记录每路 offset。
- 回放模式：按 `speed` 倍速或按真实时间推帧；Dashboard 与实验都用同一时间基准。
- 丢帧策略：每路维护有界队列；队列满时丢最旧帧，保证实时性；记录 `dropped_frames`。
- 预处理：按需缩放到 720p/1080p；YOLO 输入 640；crop 保留原始分辨率供 CLIP/VLM。

### 3.2 检测与跟踪

- 检测：Ultralytics YOLO11n，COCO `class=0`（person）；`conf=0.35` 可配；NMS 默认。
- 跟踪：ByteTrack（Ultralytics `bytetrack.yaml`）；每路独立 tracker，避免跨路 ID 串扰。
- 轨迹状态：`active/lost/ended`；`lost` 超过 `max_lost_s` 结束；结束事件进入 GIM 的 lost 生命周期。
- 设备：AutoDL 单卡 32GB，YOLO 与 CLIP 可共享 GPU；VLM 异步。
- 可选：TensorRT/ONNX 加速；本期先 PyTorch，保留导出脚本。

### 3.3 Crop 选择与质量

每条新轨迹不是立刻调 VLM，而是等轨迹稳定：

- `crop_policy`：
  - `first`：第一帧（最快，质量差）。
  - `best_after_k`（默认）：轨迹满 `k` 帧（默认 5）后，从缓冲中选质量最高的 crop。
  - `best_of_track`：轨迹结束/超时后选最佳（延迟大，评测用）。
- 质量分：
  ```
  quality = w_conf * det_conf
          + w_area * normalized_area
          + w_sharp * laplacian_sharpness
          - w_trunc * truncation_ratio
  ```
  默认权重可配；裁剪到最小边 ≥ 64px。
- 每个 local track 只发一次 `identity_query`（TID miss 时）；后续帧只更新轨迹和 EMA 特征，不重复调 VLM。

### 3.4 TID（局部轨迹缓存）

论文公式 (11)–(14) 的工程实现：

```python
# cache: (camera_id, track_id) -> CacheEntry(global_id, tier1, last_ts)
def on_track(track, crop):
    entry = cache.get((track.camera_id, track.track_id))
    if entry and (now - entry.last_ts) <= tau:
        return entry.global_id            # hit：直接复用，不调 VLM
    # miss：走 fast path + 异步 VLM
    gid = gim.associate(track, crop)
    cache.put((camera_id, track_id), CacheEntry(gid, tier1, now))
    return gid
```

- 默认 `tau=inf`（论文设置），但提供 `tau` 配置，防止长时间运行 ID switch 导致缓存错配。
- 单飞锁：同一 `(camera_id, track_id)` 并发帧只允许一次关联/一次 VLM 调用。
- **注意**：TID 只解决“同一局部轨迹不重复计算”；跨摄像头 ID 连续由 GIM 负责。

### 3.5 Fast path：CLIP 视觉编码

- 模型：`openai/clip-vit-large-patch14`（精度优先）或 `clip-vit-base-patch32`（速度优先，默认用于实时/边缘）。
- 输入：crop（RGB，resize 224）；batch 编码。
- 输出：`tier1 = L2Normalize(image_embedding)`，维度 512/768。
- 增强：
  - 轨迹级聚合：最近 M 帧 embedding 的 EMA/均值，降低单帧噪声。
  - 质量门控：质量低于阈值的 crop 不触发关联，等更好的帧。
- 可选 A/B：轻量 OSNet（公开数据训练）作为 fast-path 补充特征；默认关闭，CLIP-only 保持 zero-shot。

### 3.6 VLM / ACG（慢路径）

- 模型：Qwen2.5-VL-7B-Instruct；AutoDL 32GB 用 bf16；边缘可选 4-bit/3B。
- Prompt（论文 Fig. 3 模板）：

  > Carefully observe the person image and summarize in the following template:
  > The [gender] is wearing a [Upper_Color][Upper_Garment] and [Lower_Color][Lower_Garment] with [Shoes_Color][Shoes]. The [gender] has [Hairstyle][Hair_Color] hair and is carrying [belongings].

- 生成参数：`temperature=0`，`max_new_tokens=96`，贪心解码。
- 后处理：
  - 解析模板槽位（gender/upper/lower/shoes/hair/belongings）。
  - 解析失败 → 保留原始 caption 供 CLIP 文本编码；重试一次更严格的 prompt。
  - 统一小写、去多余标点、压缩空白。
- 缓存：`caption_cache[crop_hash] = caption`，避免重复调用；实验可复用。
- 队列：有界；VLM 慢时丢最旧请求/只保留最新 crop；优先新轨迹。
- caption 用途：
  1. Dashboard 展示（可解释）。
  2. CLIP Text Encoder → 文本特征 → Tier-2 融合。

### 3.7 跨模态融合（Tier-2）

论文描述：文本/视觉 token → Cross-Modal Attention → FFN → 残差连接视觉 → LayerNorm。论文未给出融合层权重；本期默认 **training-free**：

- 取 CLIP 视觉 token `V ∈ R^{Nv×d}`、文本 token `T ∈ R^{Nt×d}`（用 CLIP 自身的 `visual_projection`/`text_projection` 投影到 joint dim）。
- 无参数 cross-attention：`Q=V, K=T, V=T`，scaled dot-product；`A = softmax(QK^T/√d) V`。
- 融合：
  ```
  v_pool = CLIP image pooled (L2)
  t_pool = CLIP text pooled (L2)
  a_pool = mean(A) (L2)
  tier2  = L2Normalize( v_pool + alpha * a_pool + beta * t_pool )
  ```
- 默认 `α=0.2, β=0.2`；提供 `gated`（只加权 pooled）和 `visual_only` 两种降级模式。
- 可选：若有站点标定数据，训练一个很小的 linear adapter（冻结 CLIP），但**不作为默认**，以免破坏 zero-shot。
- Tier-2 到达后：
  - 更新 `IdentityRecord.tier2`。
  - 对当前 track 的候选重新打分；只有高置信度才升级/纠正，避免 ID 闪烁。

### 3.8 TCFG 时空先验

**时间编码**（论文 Eq. 15–17）：

- `dt=16`，`tau_min=2s`，`tau_max=600s`；`t` 用 session 相对时间（秒）。
- `PE[2k] = sin(t/tau_k)`，`PE[2k+1] = cos(t/tau_k)`，`tau_k = tau_min * (tau_max/tau_min)^(2k/dt)`。
- `e_t = W_t PE + b_t`；training-free 时可用固定随机投影或直接 PE。

**相机编码**：

- 有坐标：`e_c = MLP(p_c)`（2→32→16），或 fixed Fourier features（training-free）。
- 无坐标：用相机 ID embedding 或邻接图；按图距离/边先验。
- 维度 `ds=16`（可配）。

**融合向量**（论文 Eq. 20–21）：

```
h = [tier2 || e_t || e_c]
z = L2Normalize(Linear(h))
```

- 检索时同时保留 `appearance = tier2` 和 `z`；默认用 `appearance` 算 cosine，再用时空核加权（避免时间/相机在向量里双重计入）。
- 提供 `score_mode = appearance_kernel | full_vector` 供实验对比。

**检索打分**（论文 Eq. 22–25）：

```
Δt = |t_q - t_i|
Δd = ||p_q - p_i||  (或图距离)
κ_t = exp(-(max(0, Δt - μ_t))^2 / (2 σ_t^2))
κ_s = exp(-(max(0, Δd - μ_s))^2 / (2 σ_s^2))
S = cosine(appearance_q, appearance_i) * κ_t * κ_s
```

- **逐边先验**：若拓扑可用，用 `(c_from, c_to)` 边的 `μ_t/σ_t` 替代全局；空间用平面图距离或边距离。
- 默认 `μ_t=10s, μ_s=5m, σ_t=σ_s=1`；按站点/数据可配。
- 重叠相机：`κ_overlap` 可用位置/单应性给出更强先验。
- 长期回访：`identity_ttl` + `time_mode`；handoff 用最近窗口，回访可放宽/关闭时间核。

### 3.9 向量库与检索

- 默认 `FAISS IndexFlatIP`（L2 归一化后等价 cosine）；数据量 >10 万再换 IVF-PQ。
- 每条记录：`global_id, tier1, tier2, last_camera, last_ts, caption, is_staff`。
- 查询：
  1. `top_k = 64`（可配）ANN 召回。
  2. 元数据过滤：时间窗、相机可达性、排他、staff/customer。
  3. 精细打分（§3.8）。
- 接口抽象 `VectorStore`，后续可换 Milvus；本期不引入 Milvus。
- 持久化：`index.faiss` + `metadata.sqlite/json`；启动加载，退出保存。

### 3.10 GIM：全局身份关联

#### 3.10.1 候选生成

对新 tracklet q（相机 c，时间 t，Tier-1 e_q）：

1. ANN top-K（K=32–64）。
2. **拓扑/时间过滤**：候选身份 i 最后出现在相机 c_i、时间 t_i：
   - 若有边/路径 `c_i → c`：`Δt = t - t_i` 必须落在该路径可行转移时间范围 `[min_time, max_time]`。
   - 若无拓扑：用通用窗口 `[0, T_max]`（默认 300s）；有坐标时加步行速度约束。
   - 不满足 → 丢弃。
3. **排他过滤**：
   - 同一相机内，身份 i 已有活跃 track → 丢弃（除非同一 track）。
   - 非重叠/不可达相机同一时刻出现身份 i → 丢弃或强惩罚。
4. **状态先验**：最近 lost 的身份加权；活跃身份加权；staff/customer gallery 分开。

#### 3.10.2 打分

```
S = cosine(e_q, e_i)
    * κ_t(Δt; 边先验)
    * κ_s(Δd; 平面图/图距离)
    * κ_overlap(若重叠)
    * state_prior
```

- 所有分项写入 `MatchEvent.score_parts`，供调试/Dashboard。
- Tier-2 可用时，用 Tier-2 重新计算 appearance；Tier-1/Tier-2 分数加权（如 0.4/0.6）。

#### 3.10.3 决策

| 条件 | 决策 | 显示 |
|---|---|---|
| 无候选 / top1 < `tau_new` | 新建身份 | `Pxxxx`（new） |
| top1 ≥ `tau_accept` 且 `top1 - top2` ≥ `margin` | 分配 top1 | `Pxxxx`（confirmed） |
| `tau_uncertain` ≤ top1 < `tau_accept` 或 margin 不足 | 确认中 | `Pxxxx?` |
| 确认中超过 `T_confirm` 仍不满足 | 新建身份 | 新 `Pxxxx` |

- 默认保守：`tau_accept=0.82`，`tau_new=0.65`，`margin=0.05`（按 CLIP 分数分布/站点标定调）。
- **ID 稳定**：确认后不因小波动切换；只有 Tier-2 高置信度证据或人工操作才改。
- 一对多冲突：同时候选多个 track 竞争同一身份 → 取最高分，其余进入 confirm/new；批处理层可全局消解。

#### 3.10.4 更新

- `IdentityRecord.tier1 = EMA(tier1_old, tier1_new, α=0.8/0.2)`。
- 更新 `last_ts/last_camera/cameras_visited/active_tracks`。
- 轨迹结束 → `state=lost`，保留 `identity_ttl`（默认 5–10 分钟，可配）。
- 超过 TTL → 从活跃索引移到冷存储/删除（可配）。

#### 3.10.5 批处理关联（可选增强）

每 `W=5–10s`：

1. 收集新 tracklet（长度 ≥ L 帧、质量达标）。
2. 构建 tracklet × candidate identity 的代价矩阵。
3. 求解 Hungarian/ILP：
   - 每个 tracklet 至多一个身份。
   - 每个身份在每个相机每个时间窗至多一个活跃 track。
   - 非重叠相机同一时刻不能是同一身份。
   - 转移时间必须可行。
4. 只执行高置信度合并（`score > tau_merge`）；低置信度进入人工复核队列。
5. 记录 `merged/split` 事件；不频繁改已确认 ID。

> 本期先实现 fast path + 可选 batch；batch 不阻塞 Dashboard。若时间紧，可先只做 fast path。

### 3.11 Topology Manager

- **输入**：用户可选提供拓扑图/平面图；也可完全不提供。
- **图结构**：
  - 节点：camera_id、坐标、FOV、重叠标记。
  - 边：`from, to, distance_m, time_min, time_mode, time_max, overlap, homography`。
- **构建方式**：
  1. 手动导入：YAML/JSON/平面图标注。
  2. 在线学习：高置信度关联（`score > tau_learn`）记录 `(c_from, c_to, Δt)`；支持数 ≥ `min_support` 建边；用中位数/MAD 拟合时间分布。
  3. 无拓扑降级：全连接 + 通用时间窗；在线逐步学习。
- **重叠检测（可选）**：同步帧 ORB/SuperPoint + RANSAC 单应性；inlier 足够 → 标记重叠，存 homography；用于位置 handoff。
- **使用**：GIM 候选过滤、TCFG 逐边先验、异常转移检测、Dashboard 路线图。

### 3.12 身份生命周期与人工回环

- 状态：`new → confirming → confirmed → lost → expired`。
- 事件：`identity_assigned/new/confirming/merged/split/lost`。
- Dashboard 操作：
  - `merge`：把两个全局 ID 合并（人工确认同一人）。
  - `split`：把一个全局 ID 的某段轨迹拆出（人工确认误合并）。
  - 操作写入事件日志，供后续阈值分析；本期不训练模型。
- Gallery 卫生：
  - 定期检测重复身份（高相似 + 时间/拓扑兼容 + 从未共现）→ 建议合并。
  - 监控新建 ID 速率；突增说明阈值过严/碎片化。

### 3.13 实时调度与背压

- 每路有界队列；常规 5–10 FPS，站场 GPU 验证配置提高到 25 FPS（跟踪与显示一致）。
- **共享批量检测**：只加载一个 YOLO 模型；每个 batch tick 收集 6 路最新帧，一次 `model.predict` 推理 6 张图，再把检测结果分发给每路独立的 ByteTrack。相比每路一个模型、batch=1，显著提高 GPU 利用率并减少 Python 调用次数。
- 检测调度器统一控制节奏（默认 25 Hz），相机线程不再各自 sleep，否则提交相位漂移会让 batch 退化成单路推理。
- 快路径优先：CLIP/GIM 帧优先；VLM 队列独立、有界、可丢旧。
- 批处理：CLIP batch 8–32；VLM batch 1–4（视显存）。
- GPU 共享：YOLO/CLIP 顺序执行或 CUDA stream；VLM 异步；监控 VRAM。
- 背压：VLM 队列满 → 丢弃最旧/低质量请求；不影响 ID 显示。
- 目标延迟（AutoDL 32GB）：
  | 阶段 | 目标 |
  |---|---|
  | 解码/预处理 | 20–50ms/帧 |
  | YOLO11n | 20–40ms/帧 |
  | ByteTrack | 5–10ms/帧 |
  | Crop + CLIP-B/32 | 20–50ms/轨迹 |
  | GIM 关联 | <10ms/轨迹 |
  | **Fast path 合计** | **0.2–0.5s（含稳定窗口）** |
  | VLM ACG（异步） | 1–3s |
  | Dashboard 事件 | <50ms |

---

## 4. Dashboard 设计

### 4.1 布局

```
┌────────────────────────────────────────────────────────────────────┐
│ VL-ZSReID 实时看板     FPS 24.8 | P95 0.42s | VLM 3.2 calls/s      │
├──────────────────┬──────────────────┬──────────────────────────────┤
│ CAM-01           │ CAM-02           │ 跨镜匹配事件                  │
│ ┌──────┐         │ ┌──────┐         │ 14:02:11 cam2 t17 → P0007    │
│ │P0007 │         │ │P0007 │         │   来源 cam1 (1.8s前) 0.87    │
│ └──────┘         │ └──────┘         │ 14:02:09 cam3 t04 → P0012    │
├──────────────────┼──────────────────┤   新建 0.0                    │
│ CAM-03           │ CAM-04           ├──────────────────────────────┤
│ ┌──────┐         │ ┌──────┐         │ 身份列表                      │
│ │P0012 │         │ │P0007?│         │ P0007  cam1→cam2  14:02:11   │
│ └──────┘         │ └──────┘         │ P0012  cam3       14:02:09   │
└──────────────────┴──────────────────┴──────────────────────────────┘
```

### 4.2 功能

- **视频网格**：启动后 6 路全部跟踪，默认上下排布显示 `cam_01` + `cam_02`；右侧“Tracking cameras”列出所有相机的状态、检测 FPS、活跃/累计 track 数。
  - 绿：confirmed；黄：confirming；灰：new/unknown。
  - 已选 2 路时点击第 3 路，替换最早选中的一路（FIFO）；点击已选相机可移除。
  - 未选中相机仍在后台检测/跟踪，只是不传输画面。
- **25 FPS 跟踪 + 25 FPS 显示**：检测/跟踪线程按 `runtime.target_fps=25` 处理最新帧；选中相机按 `display_fps=25` 发送画面，服务端把 bbox 画进 JPEG。
  - `dashboard.box_sync: exact`（默认）：bbox 画在**产生该轨迹快照的检测帧**上，画面和框严格同帧；整路显示统一延迟一个推理周期。
  - `dashboard.box_sync: latest`：最新 bbox 画在最新原始帧上，延迟更低，但框可能落后 1–2 帧。
  - 框和画面来自同一帧，不存在浏览器缓冲导致的“框跑到人前面”问题；代价是检测链路本身约 1–2 帧延迟（框略落后，不会超前）。
- **跨镜匹配事件流**：时间、源相机/track、目标 ID、分数分项、延迟。
- **身份列表**：全局 ID、最近相机、相机访问序列、观测数、置信度、状态。
- **指标**：Batch（`6 × 25Hz`）、检测 FPS、显示 FPS（MJPEG 实际发送帧率）、活跃 track、全局 ID 数、confirming 数、累计帧数、uptime；footer 显示 batch 推理耗时和设备。
- **人工操作（M2）**：merge/split、暂停/继续、切换回放/实时。

### 4.3 技术实现

- FastAPI + WebSocket；静态 HTML/JS（无构建步骤）。
- 线程模型：每路一个 reader 线程按源 FPS 解码并保存“最新原始帧”；一个共享 batch 检测线程按 `runtime.target_fps=25` 收集各路最新帧，一次 YOLO 推理生成 6 路检测，再由每路相机线程更新自己的 ByteTrack、GIM 和状态；显示与检测解耦，检测慢只会让框更新变慢，不会拖慢视频。
- Reader 用绝对墙钟进度控制解码节奏；落后时不再 sleep，直接读下一帧追上来，避免累计慢放。
- 每路解码线程数 `runtime.decode_threads` 默认 1，避免 6 路 1440p 各自多线程解码造成 CPU 线程超卖。
- 新轨迹的 crop/CLIP/GIM 降到 `gim.associate_fps=5`；TID 命中的全局 ID 仍每帧应用，不占用检测关键路径。卡片显示 `det/dec/view/gim` 便于定位瓶颈。
- 检测线程不再编码 1440p 烧框 JPEG，避免 25 FPS × 6 路时把 CPU 吃满；`/snapshot`、`/video` 改为按需绘制/编码。
- 视频：选中相机走 `/rawvideo/{camera}.mjpg`（`display_fps=25`、`display_width=960`）。`box_sync=exact` 时从检测帧缓存取帧并画该帧对应的 bbox，再编码，画面与框严格同帧；`latest` 时用最新原始帧 + 最新 bbox。
- 显示流实际发送帧率在 MJPEG 生成器中按 1s 窗口统计，闲置 2s 后归零；检测 FPS 由检测线程 EMA 统计。
- 延迟：事件携带 `latency_ms`，Dashboard 画 CDF/时间序列（M2）。

---

## 5. 接口设计

### 5.1 内部事件（Python → 总线）

- `track_started / track_updated / track_ended`
- `identity_query`（TID miss）
- `identity_assigned / identity_confirming / identity_new / identity_merged / identity_split / identity_lost`
- `caption_ready`
- `metrics_update`

### 5.2 REST/WS

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/api/cameras` | 相机列表/状态 |
| GET | `/api/tracks` | 当前活跃 track |
| GET | `/api/identities` | 身份列表 |
| GET | `/api/events?since=` | 事件增量 |
| POST | `/api/query` | 以图/ID 查询 top-k |
| POST | `/api/identities/{id}/merge` | 人工合并 |
| POST | `/api/identities/{id}/split` | 人工拆分 |
| GET | `/video/{camera_id}.mjpg` | 服务端烧框 MJPEG 流（`tile_fps`，排障/录屏） |
| GET | `/rawvideo/{camera_id}.mjpg` | 烧框 MJPEG 流（`display_fps=25`，`box_sync` 决定检测帧/最新帧） |
| WS | `/ws/events` | 实时事件 + 1 Hz snapshot |
| GET | `/metrics` | 指标 |

### 5.3 配置示例

```yaml
runtime:
  device: cuda
  target_fps: 25
  frame_queue: 8
  clip_batch: 16
  vlm_queue: 32

cameras:
  - id: cam_01
    source: /data/videos/cam01.mp4
    location: [0.0, 0.0]
  - id: cam_02
    source: /data/videos/cam02.mp4
    location: [12.0, 3.0]

tracking:
  detector: yolo11n.pt
  conf: 0.35
  tracker: bytetrack.yaml
  crop_policy: best_after_k
  crop_k: 5

clip:
  model: openai/clip-vit-base-patch32
  device: cuda

vlm:
  backend: transformers        # transformers | ollama | mock
  model: Qwen/Qwen2.5-VL-7B-Instruct
  temperature: 0.0
  max_new_tokens: 96
  cache: /root/autodl-tmp/cache/captions.sqlite

fusion:
  mode: attention_free        # visual_only | gated | attention_free
  alpha: 0.2
  beta: 0.2

tcfg:
  enabled: true
  dt: 16
  ds: 16
  tau_min: 2.0
  tau_max: 600.0
  mu_t: 10.0
  mu_s: 5.0
  sigma_t: 1.0
  sigma_s: 1.0

gim:
  candidate_k: 64
  tau_accept: 0.82
  tau_new: 0.65
  tau_uncertain: 0.72
  margin: 0.05
  confirm_timeout_s: 3.0
  identity_ttl_s: 600
  batch_window_s: 8
  batch_enabled: false

topology:
  auto_learn: true
  min_support: 20
  edges: []                   # 可选：from/to/distance/time_min/time_mode/time_max/overlap

dashboard:
  host: 0.0.0.0
  port: 6006
  tile_fps: 6                  # 服务端烧框 MJPEG（排障/录屏）
  display_fps: 25              # 选中相机显示流目标帧率
  display_width: 960           # 原始帧下采样宽度
  display_quality: 80
  box_sync: exact              # exact | latest

tracking:
  batch: true                  # 一个共享 YOLO，6 路当前帧一次推理
  imgsz: 640
```

---

## 6. 运行时环境与模型

### 6.1 AutoDL 验证环境

- 镜像：PyTorch 2.3.0、Python 3.12、CUDA 12.1、Ubuntu 22.04。
- 硬件：vGPU-32GB、16 vCPU、62GB RAM；系统盘 30GB（模型必须放 `/root/autodl-tmp`）。
- 无 Docker（AutoDL 容器通常不支持 Docker-in-Docker）；用 venv/conda + 本地进程。
- 依赖：`transformers>=4.49`、`qwen-vl-utils`、`ultralytics`、`faiss-cpu`、`fastapi`、`uvicorn`、`opencv-python-headless`、`numpy`、`scipy`、`pyyaml`、`pillow`、`pytest`。
- 模型：
  - YOLO11n（Ultralytics）。
  - CLIP ViT-B/32 默认；ViT-L/14 精度档。
  - Qwen2.5-VL-7B-Instruct（bf16，约 16GB）。
- 缓存目录：`HF_HOME`、`TORCH_HOME`、`MODELSCOPE_CACHE`、caption cache 全部指向 `/root/autodl-tmp`。
- 端口：FastAPI `6006`；通过 AutoDL 自定义服务/SSH 隧道访问 Dashboard。

### 6.2 模型档位

| 档位 | 检测 | 视觉特征 | VLM | 用途 |
|---|---|---|---|---|
| 精度 | YOLO11n | CLIP-L/14 | Qwen2.5-VL-7B bf16 | AutoDL 效果上限 |
| 均衡（默认） | YOLO11n | CLIP-B/32 | Qwen2.5-VL-7B bf16/4bit | 实时演示 |
| 轻量 | YOLO11n | CLIP-B/32 | Qwen2.5-VL-3B / BLIP | 边缘/降级 |
| Mock | YOLO11n | 随机/固定 | 模板 caption | 单测/CI |

---

## 7. 性能与精度指标

### 7.1 实时指标

- 端到端延迟：首次检测 → 全局 ID 显示（P50/P95/P99）。
- 分阶段延迟：解码、YOLO、ByteTrack、crop、CLIP、GIM、Dashboard。
- 吞吐：处理帧率（每路/全局）、tracklet 处理速率。
- 资源：GPU 利用率、VRAM、CPU、队列长度、丢帧率。
- VLM：调用数、队列长度、平均/P95 生成延迟、缓存命中率、TID 命中率。

### 7.2 关联指标

- **路径连续率**：一个人经过 k 个相机，全局 ID 在 k 个相机中一致的比例。
- **Handoff P50/P95**：每次相机转移，从首次检测到正确 ID 显示的时间。
- **ID switch rate**：每 100 次相机转移的 ID 切换次数。
- **Fragmentation**：每人每 session 的平均全局 ID 数。
- **False merge rate**：不同人被合并到同一 ID 的比例。
- **Duplicate ID rate**：同一人被分配多个 ID 的比例。
- **Confirming rate**：需要“确认中”的比例及平均确认时间。
- **Gallery growth**：每小时新建身份数。

### 7.3 检索指标（有 GT 时）

- Rank-1 / Rank-5 / mAP（tracklet-level 与 image-level）。
- Pair AUC / EER / Accuracy@FPR=1%/5%。
- 有 GT 时按相机对、白天/夜晚、遮挡/拥挤分组统计。

### 7.4 无 GT 时的替代指标

- Cycle consistency：A→B→A 回到同一 ID。
- Uniqueness：同一 ID 不出现不可能的同时/异地。
- Transition plausibility：转移时间/拓扑合理性。
- Gallery growth / score margin 漂移。
- 人工抽检：每天随机 20 个事件，标对/错。

---

## 8. 实验与验收方案（算法端）

### 8.1 数据

- 用户提供的 2–8 路（后续可扩）视频；优先时间同步。
- 若有多天/多时段数据，按 session 划分；不要用同一时间段做“调参+验收”。
- 有 GT 时：至少 50–100 个跨镜身份 / 200–500 条 tracklet 对。
- 无 GT 时：脚本化走镜（5–10 人 × 5–10 条路线）+ 人工抽检 + 无监督指标。

### 8.2 实验

| 编号 | 实验 | 变量 | 指标 | 产出 |
|---|---|---|---|---|
| E0 | 数据/跟踪审计 | 视频、YOLO/ByteTrack 参数 | 轨迹数/长度、crop 质量、FPS | 数据报告 |
| E1 | Fast path 关联 | CLIP-B/L、topology on/off、候选 K | 路径连续率、handoff、false merge | 基线表 |
| E2 | Slow path 精修 | visual_only/gated/attention_free、VLM 7B/3B | 连续率、Rank-1/mAP（有 GT）、caption 解析率 | 消融表 |
| E3 | TID/阈值 | τ、tau_accept/margin、TTL | VLM 调用数、延迟、连续率 | 配置建议 |
| E4 | 多相机路线 | 2/4/8 路；重叠/非重叠；遮挡/交叉 | 路径连续率、handoff P95、ID switch | 主结果 |
| E5 | 鲁棒性 | 白天/夜晚、低分辨率、拥挤 | 指标 delta、失败案例 | 鲁棒性报告 |
| E6 | 实时性能 | FPS、流数、batch、VLM 队列 | 吞吐、P95、GPU/VRAM、丢帧 | 容量报告 |
| E7 | Dashboard | — | 事件正确性、可操作性、延迟 | Demo 录像 |

### 8.3 建议验收线（按实际数据校准）

- Fast path：路径连续率 ≥85–90%；false merge ≤1–2%；handoff P95 ≤1s。
- 系统：2–8 路 × 5–10 FPS，GPU/VRAM 在 32GB 内；Dashboard 事件延迟 <500ms。
- VLM：caption 解析率 ≥95%；异步精修不阻塞 ID。
- 人工抽检：确认后 ID 稳定，无频繁闪烁。

> 注：论文校园数据 96.5% Rank-1 是私有数据 + tracklet 聚合 + 特定评测；本方案不承诺复刻该绝对数字，以自建数据和公开协议实测为准。

---

## 9. 代码结构（建议）

```
VL-zsReID/
├── docs/
│   └── ALGORITHM_ARCHITECTURE.md
├── configs/
│   ├── default.yaml
│   └── demo.yaml
├── vlzsreid/
│   ├── core/
│   │   ├── types.py            # Camera/Frame/Track/Tracklet/Identity/MatchEvent
│   │   ├── config.py
│   │   └── events.py
│   ├── io/
│   │   ├── video_source.py     # 文件/RTSP
│   │   ├── replay.py           # 多路回放、时间基准
│   │   └── time_sync.py
│   ├── tracking/
│   │   ├── detector.py         # YOLO11n
│   │   ├── tracker.py          # ByteTrack
│   │   ├── crop_selector.py
│   │   └── service.py
│   ├── embedding/
│   │   ├── clip_encoder.py     # Tier-1
│   │   └── fusion.py           # Tier-2 training-free
│   ├── vlm/
│   │   ├── base.py
│   │   ├── hf_backend.py       # Qwen2.5-VL
│   │   ├── ollama_backend.py
│   │   ├── mock_backend.py
│   │   ├── acg.py              # prompt/解析/缓存
│   │   └── service.py          # 异步队列
│   ├── identity/
│   │   ├── gim.py              # 全局关联
│   │   ├── candidate.py        # ANN + 拓扑/时间过滤
│   │   ├── scoring.py          # cos × κt × κs
│   │   ├── lifecycle.py        # active/lost/TTL/merge/split
│   │   ├── topology.py         # 图/边先验/在线学习
│   │   └── batch.py            # 可选 Hungarian/ILP
│   ├── retrieval/
│   │   ├── vector_store.py     # FAISS
│   │   └── tcfg.py             # 时间/相机编码 + 打分
│   ├── pipeline/
│   │   ├── orchestrator.py
│   │   ├── queues.py           # 背压
│   │   └── metrics.py
│   ├── api/
│   │   ├── server.py           # FastAPI
│   │   ├── ws.py
│   │   └── mjpeg.py
│   └── dashboard/
│       ├── index.html
│       └── static/
├── scripts/
│   ├── run_demo.py
│   ├── run_replay_eval.py
│   ├── benchmark_stages.py
│   └── export_events.py
├── tests/
│   ├── test_gim.py
│   ├── test_topology.py
│   ├── test_scoring.py
│   ├── test_tid.py
│   └── test_api.py
└── pyproject.toml
```

---

## 10. 实施计划

| 阶段 | 内容 | 产出 | 预估 |
|---|---|---|---|
| **M0** | 骨架、配置、类型、视频回放、YOLO+ByteTrack、Dashboard 雏形 | 能显示多路跟踪框 | 2 天 |
| **M1** | CLIP fast path、FAISS、GIM 贪心关联、拓扑降级 | 两路/多路全局 ID 叠加 | 3 天 |
| **M2** | Dashboard 完整（事件流/身份列表/指标/merge-split）、TID、轨迹聚合 | 可演示的实时跨镜看板 | 2 天 |
| **M3** | VLM/ACG、Tier-2 融合、异步精修、caption 展示 | 快慢双路径完整 | 3 天 |
| **M4** | 拓扑在线学习、batch 关联、评测指标/回放评测 | 精度/延迟报告 | 2–3 天 |
| **M5** | 文档、Demo 录像、参数整理 | 可交付算法端 | 1–2 天 |

总计约 **2–3 周**（不含用户数据准备/标注）。

---

## 11. 风险与备选方案

| 风险 | 影响 | 备选 |
|---|---|---|
| CLIP fast path 跨镜精度不足 | 早期 ID 错/新建多 | Tier-2 异步精修；轨迹聚合；可选 OSNet fast path A/B；保守阈值 |
| VLM 7B 太慢 | caption/Tier-2 延迟 | 异步 + 缓存 + batch；3B/4bit；边缘/外部服务 |
| 拓扑未知/不准 | 候选集大/误配 | 全连接 + 时间/速度先验；在线学习；人工修正 |
| 无 GT | 无法量化 | 脚本化走镜 + 人工抽检 + 无监督指标；公开数据回归 |
| AutoDL 磁盘/环境 | 模型装不下 | 数据盘缓存；4-bit/3B；无 Docker 方案 |
| Dashboard 多路视频卡顿 | 演示效果差 | 缩略 MJPEG + 选中相机全帧率；前端只画事件 |
| ID 闪烁 | 体验差 | 确认后不自动切换；batch 只做高置信合并；人工 merge/split |
| 销售制服相似 | staff 误合并 | staff 独立 gallery/标签；本期先留接口 |
| 摄像头时间不同步 | TCFG 失效 | 用户已确认会同步；仍提供 offset 校准/通用窗口降级 |

---

## 12. 待确认事项

1. **视频**：几路、分辨率、FPS、时长、文件格式；是否已时间同步（用户已确认会同步）。
2. **拓扑**：是否提供拓扑图/平面图/相机坐标/重叠关系。
3. **GT**：能否提供跨镜身份标注（50–100 人 / 200–500 对）？没有的话我们加标注工具 + 脚本化走镜。
4. **销售**：是否需要识别销售个人，还是只需区分/排除？本期先不做，留 staff gallery 接口。
5. **模型**：AutoDL 上是否直接用 Qwen2.5-VL-7B（32GB 可跑 bf16）？是否接受 caption 为英文？
6. **Dashboard**：通过 AutoDL 端口/SSH 隧道访问是否可行。
7. **数据盘**：`/root/autodl-tmp` 大小；HuggingFace/ModelScope 访问是否顺畅。

---

## 13. 附：关键公式速查

- TID：`h = 1[q ∈ P_{t-1} ∧ (t - t_q) ≤ τ]`；`τ=∞` 默认。
- TCFG 时间：`PE[2k]=sin(t/τ_k)`，`PE[2k+1]=cos(t/τ_k)`，`τ_k=τ_min(τ_max/τ_min)^(2k/dt)`，`dt=16`，`τ_min=2s`，`τ_max=600s`。
- 融合：`z = L2Norm(Linear([tier2 || e_t || e_c]))`。
- 检索：`S = cos(app_q, app_i) · κ_t(Δt) · κ_s(Δd)`；`κ_t=exp(-(max(0,Δt-μ_t))²/(2σ_t²))`，`κ_s` 同理。
- 默认：`μ_t=10s`，`μ_s=5m`，`σ_t=σ_s=1`。
- GIM 决策：`top1 ≥ τ_accept 且 margin ≥ δ → assign`；`τ_uncertain ≤ top1 < τ_accept → confirming`；否则新建。

---

## 14. M0 实现状态（2026-12-01）

| 模块 | 文件 | 状态 |
|---|---|---|
| 配置/类型 | `vlzsreid/core/config.py`、`core/types.py` | ✅ |
| 视频/合成源 | `vlzsreid/io/video_source.py`、`io/synthetic.py` | ✅ |
| 检测/跟踪抽象 | `vlzsreid/tracking/detector.py`、`tracking/tracker.py` | ✅ |
| 跟踪生命周期 | `vlzsreid/tracking/service.py` | ✅ |
| 编排/背压/绘制 | `vlzsreid/pipeline/orchestrator.py`、`pipeline/draw.py` | ✅ |
| Dashboard/API | `vlzsreid/api/server.py`、`dashboard/*` | ✅ |
| 启动 CLI | `vlzsreid/cli/run_demo.py` | ✅ |
| 测试 | `tests/` | ✅ 12 passed |
| YOLO11n+ByteTrack | `UltralyticsBackend` | ✅ 代码就绪；需 AutoDL 安装 `ultralytics`+torch 后验证 |
| CLIP/GIM/VLM | — | ⏳ M1–M3 |

**M0 已验证**（CPU-only WSL，无模型权重）：

- 3 路合成摄像头：稳定局部 track ID、Dashboard 视频墙、MJPEG、WebSocket 事件。
- 2 路视频回放：帧率控制、跳帧、motion/IoU fallback、bbox 叠加。
- API：`/health`、`/api/cameras`、`/api/tracks`、`/api/metrics`、`/api/events`、`/snapshot/{camera}.jpg`、`/ws/events`。
- `pytest -q`：12 passed。

**已知限制**：

- M0 只显示局部 track ID，跨镜全局 ID 在 M1。
- `motion_iou` 只是无模型 fallback；真实精度用 `yolo11_bytetrack`。
- MJPEG 每路一个 HTTP 连接；浏览器同域并发约 6 路，M1 增加合并/JPEG-over-WS 墙模式。
- Dashboard 的“Cross-camera events”面板在 M0 展示单相机 track 生命周期事件，M1 接入跨镜匹配事件。

---

## 15. M1 实现状态（2026-12-01）

| 模块 | 文件 | 状态 |
|---|---|---|
| CLIP/Mock 嵌入 | `vlzsreid/embedding/base.py`、`embedding/clip_encoder.py` | ✅ |
| Crop 选择 | `vlzsreid/tracking/crop_selector.py` | ✅ `best_after_k` |
| TID 缓存 | `vlzsreid/identity/tid.py` | ✅ 局部 track 级 |
| 向量库 | `vlzsreid/retrieval/vector_store.py` | ✅ Numpy cosine |
| TCFG 核 | `vlzsreid/retrieval/tcfg.py` | ✅ 时间/空间 Gaussian |
| 拓扑 | `vlzsreid/identity/topology.py` | ✅ auto_line + 未知降级 |
| GIM | `vlzsreid/identity/gim.py` | ✅ fast path + 生命周期 |
| 编排接入 | `vlzsreid/pipeline/orchestrator.py` | ✅ TID→embed→GIM→事件 |
| Dashboard | `vlzsreid/dashboard/*` | ✅ 全局 ID + 身份面板 |
| 数据审计 | `scripts/audit_labels.py` → `docs/DATA_AUDIT.md` | ✅ |
| Link 评测 | `scripts/eval_link_pairs.py` | ✅ 待真实 CLIP 跑阈值 |
| 检测数据准备 | `scripts/prepare_detector_dataset.py` | ✅ |

**M1 已验证**（CPU-only，mock embedder + motion fallback）：

- 6 路视频回放：每路局部 track ID；新轨迹进入 GIM 后获得全局 ID；
  身份面板/`/api/identities`/跨镜事件正常。
- 25 FPS 跟踪/显示：后台 6 路检测/跟踪；前端初始上下显示 cam_01 + cam_02，
  点击其他相机替换最早选中视图；`/rawvideo` 按 25 FPS 发送最新帧并烧框，
  1 Hz snapshot 同步相机/身份/指标。合成 6 路实测显示流 25.0 FPS；
  CPU-only motion fallback 在真实 6 路上会饱和，GPU/YOLO 为部署路径。
- 共享批量检测：一个 YOLO 模型、一次 6 帧推理；快速 fake predictor 实测
  batch=6、24.95 batch/s、各路检测 ~25 FPS。ByteTrack 适配已在
  ultralytics 8.4.225 上验证，真实 6 帧 batch predict 在 CPU 上验证通过。
- `pytest -q`：41 passed（含 vector store、TCFG、topology、TID、crop、GIM、
  API、batch 调度、ByteTrack 适配、exact/latest 显示同步；torch 测试已运行）。

**M1 待 GPU 验证**：

- `embedding.backend=clip` 的真实 CLIP 精度与延迟；
- 用 `scripts/eval_link_pairs.py --backend clip` 在 link 标注上标定
  `tau_accept/tau_uncertain/margin`；
- `tracking.backend=auto` 的 YOLO11n+ByteTrack 在 6 路视频上的吞吐。

**M1 已知限制**：

- GIM 是贪心 per-tracklet，批量 Hungarian/ILP 在 M2；
- 无 Tier-2 VLM 融合，caption 为空；
- 同相机冲突已过滤，但跨相机并发同一 ID 仍可能出现（M2 全局约束）；
- 显示框直接烧进最新原始帧，不做客户端插值；框最多比画面晚 1–2 个检测帧；
- `Dajixiang_link` 存在 many-to-one 歧义，路径级 GT 需要清洗。

---

## 16. 训练模块（检测 + ReID）

| 训练 | 脚本 | 数据 | 产物 |
|---|---|---|---|
| 检测 | `scripts/train_detector.py` | `Dajixiang_detect`（YOLO 格式，1fps，2 路） | `runs/detect/site_det/weights/best.pt` |
| ReID 数据 | `scripts/prepare_reid_data.py` | camera_001 ID-disjoint + link 组件划分 | `data/label/reid_splits/*` |
| CLIP 特征 | `scripts/extract_clip_features.py` | 4,220 ReID crop + link crop | `reid_features/features.npz` |
| ReID 头 | `scripts/train_reid.py` | 冻结 CLIP 特征 + ArcFace + triplet + link pair | `runs/reid_head/best.pt` |

- ReID 训练选择 **冻结 CLIP + 小头**：ReID 标注是单相机闭集（315 ID），
  从头训 CNN 容易过拟合；头同时用 camera_001 ID 分类和 link 跨镜 pair 监督。
- 推理接入：`embedding.head_checkpoint` 指向 `best.pt`，`ClipEmbedder` 在
  CLIP 特征后接 ReID 头，再 L2 normalize。
- 训练细节与命令见 `docs/TRAINING.md`。
- 实际训练需 AutoDL/GPU；本地只验证了数据划分和 dry-run。
