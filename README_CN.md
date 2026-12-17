# SoundForge 游戏与电影音效引擎

![Python 3.10+](assets/badge-python.svg)
![21 AI Tool Schemas](assets/badge-tools.svg)
![48kHz / 24-bit WAV](assets/badge-audio.svg)
![MIT License](assets/badge-license.svg)

**[English README (README.md)](README.md)** · **[独立 Skill 文件目录](skills/)** · **[运行示例](examples/)**

**SoundForge** 是一套本地优先的**游戏与电影音效（SFX）混合生成、三维空间声学渲染、帧级多轨同步混音与母带引擎**，专为**独立游戏开发者、音效设计师及 AI 智能体（Claude Code / Cursor / Codex / Gemini / OpenAI Tool Use）**打造。它将物理声学程序化合成、开源 CC0 真实麦克风录音、外部 AI 干声接入、真实空间 IR 卷积混响与 21 个标准 JSON Schema 工具统一封装在一个 Python 工具包中。

| 核心能力 | SoundForge（本地混合引擎） | 付费音效素材库 | 云端 AI 音效 SaaS | 传统手动 DAW 工作流 |
| :--- | :--- | :--- | :--- | :--- |
| **运行与成本** | 100% 本地 Python，MIT 开源，零单次费用 | 订阅制 / 按素材包收费 | 按次扣费 + 云端排队延迟 | DAW + 插件订阅 + 大量手工工时 |
| **游戏级交付** | `<5ms` 零交叉切头、Round-Robin 单步切片、`sound_bank_manifest.json` | 长条原始录音，需手动裁切 | 未切头、无变体清单 | 手动切分、重命名与导出 |
| **3D 空间与音画同步** | 3D 坐标、ITD/HRTF、多普勒、BTM 遮挡绕射、真实 IR、24–120fps 对齐 | 仅干声或固定立体声 | 无帧级时间轴与空间轨迹 | 手动写自动化包络 |
| **AI 智能体调用** | 原生 21 个 Tool Use Schema + CLI JSON 输出 + 自愈式报错提示 | 无 | 仅网页或简单 API | 无 |

---

**在线交互声学控制台与文档：** [https://waterdolphinkiller.github.io/soundforge-sfx-engine/](https://waterdolphinkiller.github.io/soundforge-sfx-engine/)

## 核心功能详解

### 1. 三级混合声源路由架构（真录音优先，离线无缝回退）
SoundForge 不会强迫你在“纯合成”与“纯素材”之间二选一，每个动作或事件都会按以下优先级自动路由：
- **Tier 1A — 显式多轨真实 WAV 叠层配方（`layers`）**：加载一个或多个本地 WAV，执行毫秒级时间偏移、半音变调（`resample` 降调拉长增重 / `phase_vocoder` 保时长变调）、独立变速、倒放（`reverse: true` 制作前置反向吸气）、高低通 EQ、连续动态低通扫频（`exp` 单向 / `bell` 钟形扑面打开再退潮）、电子管非对称饱和、瞬态整形与三段动态压缩。
- **Tier 1B — 外部 AI 干声接入（`ai_stem`）**：支持对接 `elevenlabs`、`http_webhook` 或 `local_wav`，按 Prompt 自动做 SHA-256 本地缓存，离线或接口异常时自动回退物理拟音。
- **Tier 2 — 本地素材库自动检索（`sample_vault_dir`）**：按动作名或配方槽位关键词（如 `fire_ignition`、`beast_growl`、`fire_jet_roar`、`fire_crackle`、`falling_pebbles`）自动匹配本地 WAV，并注入随机音高微扰防止连发“机关枪效应”。
- **Tier 3 — 零依赖物理声学自动回退**：无本地素材且断网时，自动使用底层数学物理声学引擎离线合成。

### 2. 物理与数学声学合成核心
- **武器声学引擎（`WeaponSoundEngine`）**：覆盖 **13 种武器动作**（拔剑、收剑锁扣、挥动、斩击、重劈、刺击、格挡、兵器交击、旋转、武器掉落多次几何弹跳、拉弓吱呀、箭矢离弦破空、投掷）与 **11 种武器**（长剑、大剑、短剑、匕首、长矛、长柄武器、战斧、战锤、弓、魔法武器、科幻武器）。底层采用 Timoshenko / 欧拉-伯努利梁色散啾声、双生简并模态剑鸣拍频、赫兹 / Hunt-Crossley 非线性接触刚度、Stick-Slip 粘滑摩擦与 FW-H 气动偶极破风模型。
- **生物力学脚步、衣物与搏击拟音（`FootstepEngine` / `ClothSoundEngine` / `BodyImpactEngine`）**：
  - **三阶段步态模型**：脚跟触地（Heel Strike）→ 足弓承重挤压（Midfoot Roll）→ 前掌蹬地微擦（Toe-Off Scuff），覆盖 **10 种地面材质**（石板、木地板、草地、沙地、雪地、水面、金属地板、泥地、瓷砖、碎石），专门建模了水面 Prosperetti-Minnaert 气泡脉动与雪地/碎石 Weibull-Poisson 颗粒雪崩。
  - **衣物与拳脚搏击**：粉红噪声经纬织物摩擦、皮革粘滑吱呀、可选护甲金属微碰；独立身体撞击引擎支持拳击（`punch`）、踢击（`kick`）、全身撞击/跌倒（`body_impact` / `object_fall`），包含皮肉脆响瞬态与 85–145Hz 胸腔空腔低频共鸣。
- **电影 6 层重击、Friedlander 激波爆炸与能量特效（`ImpactCore` / `ExplosionEngine` / `EnergySoundEngine`）**：
  - 6 层独立可调权重重击：赫兹瞬态、中低频主体、超低频次谐波下潜、材质碎屑簇、色散模态尾音、前置反向吸音 + 冲击波。
  - 6 阶段物理爆炸：Friedlander 超压曲线 + Burgers 非线性激波陡化撕裂、超音速压力波、布朗噪声主体 + 大地先导地震波、碎石坍塌与远场滚雷尾音。
  - 魔法与科幻能量音效：`energy_charge`（蓄力）、`energy_release`（爆发）、`energy_beam`（光束）、`spatial_slash`（空间次元斩）。

### 3. 游戏高频真实拟音、7 件套 UI 套件与 Round-Robin 单步切片包
- **开源真实录音自动拉取（`OpenRealFoleyFetcher`）**：内置精选 CC0 / Wikimedia Commons / Kenney 真实棚录与野外实录清单（雪地、碎石、木地板、浅水洼、水泥、地毯、木门/铁门、UI 实体触感），也支持自由英文关键词检索 Wikimedia Commons，并自动转码缓存为 48kHz 立体声 WAV。
- **游戏音效自然语言总入口（`soundforge_auto_game_sfx`）**：直接传入中文或英文需求列表（如 `["整套游戏UI按钮与面板音效", "木门打开", "雪地单步变体"]`），自动完成意图分类、真录音拉取、`<5ms` 零交叉瞬态切头（保证游戏按键零延迟手感）、SNR 底噪门限清理、长录音自动瞬态切片生成 Round-Robin 单发变体包，并导出标准 `sound_bank_manifest.json`（可直接导入 Unity / Unreal / Godot）。
- **同族风格 7 件套 UI 音效（`soundforge_render_ui_sound_kit`）**：一键生成音色统一、层级分明的 `hover`、`click`、`confirm`、`cancel`、`panel_open`、`panel_close`、`error`，提供 3 种材质风格家族（`minimal_glass_wood` 极简玻璃木质、`scifi_tactile` 科幻机械触感、`fantasy_parchment` 奇幻羊皮纸）。
- **5 维电影级大招配方（`soundforge_render_cinematic_recipe`）**：内置 `dragon_breath`（巨龙吐息）与 `fire_breath`（火焰吐息），自动串联前置倒放吸气、爆燃前 75ms 硬静音抽空、多层降调爆燃、钟形动态扫频火浪、火星余烬，并在洞穴/城堡场景自动注入 `-16dB` 洞顶震落碎石环境互动微声。

### 4. 三维双耳空间声学与真实 IR 卷积
- 支持摄像机相对三维坐标 `(x, y, z)`、动态等功率声像移动（`left_to_right` / `right_to_left` / `center`）、亚采样分数延迟线双耳时间差（ITD）与背侧耳头部高频阴影（最高 `-7.5dB`）。
- ISO 9613 大气高频吸收、近场低频邻近效应、可选真实声速延迟（`d / 343 m/s`）、多普勒频移与 Biot-Tolstoy-Medwin（BTM）障碍物棱边绕射。
- 内置 **10 种声学空间**（小房间、大厅、城堡、地下洞穴、森林、峡谷、城市街道、开阔战场、隧道、金属空间），并支持通过 `ir_vault_dir` 或 `custom_ir_wav` 自动加载真实空间脉冲响应（IR）做 FFT 卷积混响。

### 5. 帧级音画同步、11 轨动态混音、母带与 SoundQA 质检修复
- **8 阶段微时序自动展开**：开启 `decompose_action_phases: true` 后，一次重劈或兵器格挡会自动展开为“蓄力衣料摩擦（-140ms）→ 加速破风（-55ms）→ 接触金属铮鸣（0ms）→ 6 层重击冲击”。
- **11 条独立音轨与 AI 声音导演**：自动分流至 11 条专业音轨（Dialogue / Footstep / Weapon / Cloth / Impact / Explosion / Magic / Environment / Ambience / Music / Cinematic FX），执行频谱选择性闪避（压低背景中高频而不产生低频抽吸感）以及高潮前心理声学微留白 / 硬静音抽空。
- **棚录 AAA 母带链与 ITU-R BS.1770-4 响度达标**：`<120Hz` 低频单声道锁定 + `>800Hz` M/S 立体声展宽、双包络瞬态塑形、棚录塑形 EQ、轻度并联模拟饱和，按 **YouTube（-14 LUFS） / Streaming / Film（-24 LUFS） / Game（-18 LUFS） / Broadcast（-23 LUFS）** 自动对齐积分响度与 4 倍过采样真峰值（True Peak）。
- **14 项 SoundQA 自动质检与热修复**：自动检测缺失缓冲、峰值削波、静音、首尾爆音、时长异常、波形机械重复、超过半帧的音画不同步、被淹没事件（低于最响事件 30dB）、LUFS 偏离、真峰值超标与 4kHz 以上高频发闷，并自动执行削波软限幅与淡入淡出修复。

---

## 安装方式

```bash
git clone https://github.com/waterdolphinkiller/soundforge-sfx-engine.git
cd soundforge-sfx-engine
pip install -e .
```

可选依赖说明：
- **FFmpeg**（需在系统 `PATH` 中）：仅在使用 `OpenRealFoleyFetcher` 下载并转码 `.mp3`/`.ogg` 开源真实录音时需要；离线物理合成与本地 `.wav` 叠层零外部二进制依赖。
- **OpenCV**（`pip install -e ".[vision]"`）：仅在需要直接对视频文件做光流动作/镜头切点检测时安装。

---

## 快速上手

### 1. 命令行模式（CLI）
每次调用均向 `stdout` 输出结构化 JSON（日志输出到 `stderr`），天然适合脚本批处理与 AI 智能体调用：

```bash
# 查看全部 21 个可调用工具
soundforge list

# 查看所有合法参数枚举（32种动作、11种武器、16种材质、12种预设、5种响度标准）
soundforge call soundforge_list_options

# 运行内置 7 动作城堡战斗场景自检（自动生成 Master WAV 与独立分轨 Stems）
soundforge self-test --output-dir ./soundforge_output

# 用 JSON 文件一键配音完整战斗场景（推荐：避免 Windows PowerShell 引号转义问题）
soundforge call soundforge_score_complete_scene --input-file examples/battle_scene_request.json

# 一键渲染 5 维电影级“巨龙吐息”大招音效
soundforge call soundforge_render_cinematic_recipe --input-file examples/dragon_breath_recipe.json

# 一键生成游戏 UI 7件套 + 开关门 + Round-Robin 单步切片 + sound_bank_manifest.json
soundforge call soundforge_auto_game_sfx --input-file examples/game_sfx_batch_request.json
```

> 无需安装也可直接运行 `python soundforge.py ...` 或 `python -m soundforge ...`。

### 2. Python API 与 AI Tool Use 集成

```python
from soundforge import OPUS_TOOLS_SCHEMA, SoundForgeEngine, dispatch_tool_call

# 直接把 OPUS_TOOLS_SCHEMA 注册为 Claude / OpenAI / Gemini 的 tools 定义
print(f"已加载 {len(OPUS_TOOLS_SCHEMA)} 个 SoundForge 工具")

engine = SoundForgeEngine(workspace_dir="./soundforge_output")
res = dispatch_tool_call(
    "soundforge_generate_weapon_sound",
    {
        "action_type": "weapon_clash",
        "weapon_type": "longsword",
        "primary_material": "steel",
        "secondary_material": "iron",
        "velocity": 16.0,
        "sync_timestamp": 0.5,
        "environment_type": "castle",
        "output_wav_path": "./soundforge_output/clash.wav",
    },
    engine=engine,
)
print(res["ok"], res["audio_asset"]["file_path"])
```

---

## 全部 21 个工具速查表

| 编号 | 工具名 | 功能说明 | 必填参数 |
| :-: | :--- | :--- | :--- |
| 1 | `soundforge_generate_weapon_sound` | 13 种武器动作 × 11 种武器物理声学合成 | `action_type`, `sync_timestamp` |
| 2 | `soundforge_generate_foley` | 三阶段脚步、衣物/皮甲摩擦、拳击、踢击、身体摔倒 | `foley_type`, `sync_timestamp` |
| 3 | `soundforge_generate_impact_and_explosion` | 6 层电影重击与 6 阶段 Friedlander 激波爆炸 | `mode`, `sync_timestamp` |
| 4 | `soundforge_generate_energy_fx` | 魔法与科幻能量特效（蓄力/释放/光束/次元斩） | `fx_type`, `sync_timestamp` |
| 5 | `soundforge_score_complete_scene` | 完整场景一键配音、微时序展开、11 轨混音、QA 修复与导出 | `actions` |
| 6 | `soundforge_auto_game_sfx` | 游戏自然语言全自动配音总入口（输出 WAV + 清单 JSON） | `requests`, `output_dir` |
| 7 | `soundforge_render_ui_sound_kit` | 一键生成同族风格 7 件套游戏 UI 音效（`<5ms` 切头） | `output_dir` |
| 8 | `soundforge_render_door_sfx` | 真实录音驱动的木门/重门开门、关门、门轴吱呀声 | `output_wav` |
| 9 | `soundforge_fetch_open_real_foley` | 拉取并转码缓存 CC0 / Wikimedia 真实麦克风录音为 48kHz WAV | `slot_or_query` |
| 10 | `soundforge_render_real_footsteps` | 100% 真实录音底料脚步声（雪地/碎石/木地板/水洼） | `surface`, `output_wav` |
| 11 | `soundforge_render_cinematic_recipe` | 一键渲染 5 维电影级大招配方（`dragon_breath` / `fire_breath`） | `recipe_name`, `output_master_wav` |
| 12 | `soundforge_bootstrap_vault_layout` | 一键创建标准真录音素材库与真实 IR 目录骨架 | `base_dir` |
| 13 | `soundforge_inspect_sample_vault` | 扫描本地 WAV 素材库（返回时长、频谱质心与路径） | `vault_dir` |
| 14 | `soundforge_load_and_layer_samples` | 多层真实 WAV 叠加、变调/变速、倒放、动态扫频与后期塑形 | `event_type`, `sync_timestamp`, `layers` |
| 15 | `soundforge_ingest_ai_stem` | 接入 `local_wav` / `elevenlabs` / `http_webhook` AI 干声并缓存 | `event_type`, `provider`, `sync_timestamp` |
| 16 | `soundforge_build_sound_prompt` | 将画面动作描述转为专业音效设计表与 Text-to-Audio 提示词 | `visual_description` |
| 17 | `soundforge_match_reference_audio` | 零波形克隆：用 1D Wasserstein 频谱分析反演合成参数 | `wav_path` |
| 18 | `soundforge_validate_and_repair_timeline` | 运行 14 项 SoundQA 检测并自动修复削波/爆音 | *（无）* |
| 19 | `soundforge_mix_and_export` | 对同一进程会话内累积的音效同步、混音、质检并导出母带 | `output_master_wav` |
| 20 | `soundforge_list_options` | 列出全部合法参数取值与数值边界 | *（无）* |
| 21 | `soundforge_reset_session` | 清空当前会话内累积的音效事件、分轨与母带 | *（无）* |

---

## 专门使用本工具的 4 套 Agent Skills（可直接复制使用）

仓库 [`skills/`](skills/) 目录已内置以下 4 套独立 `SKILL.md` 文件，可直接复制到 `.claude/skills/`、`.cursor/skills/` 或任意支持 Agent Skills 的平台中，让大模型像资深音效设计师一样稳定调用 SoundForge、零参数幻觉。

### Skill 1：`soundforge-game-sfx-builder`（游戏 UI 套件、开关门与 Round-Robin 脚步包）

```markdown
---
name: soundforge-game-sfx-builder
description: 使用 SoundForge 批量生成游戏级 UI 7件套、开关门音效与 Round-Robin 单步脚步切片包，保证 <5ms 零延迟切头并导出 sound_bank_manifest.json。
---

当用户需要为 Unity / Unreal / Godot / Web 游戏制作界面、门机关或脚步音效时，按以下步骤执行：
1. 根据需求选择最优入口：
   - 混合批量需求（UI + 门 + 脚步 + 清单）：把需求写入 JSON 文件并执行：
     `soundforge call soundforge_auto_game_sfx --input-file <req.json>`
   - 仅生成同风格 UI 7件套：调用 `soundforge_render_ui_sound_kit`，按游戏美术风格选择 `style`（`minimal_glass_wood` / `scifi_tactile` / `fantasy_parchment`）。
   - 仅生成开关门：调用 `soundforge_render_door_sfx`（`action`: `open|close|creak`，`material`: `wood|heavy`）。
   - 需要游戏引擎防重复单发切片包时，在请求描述中包含“单步变体”或“oneshot”。
2. 检查返回 JSON 中的硬性游戏音频指标：
   - `lead_silence_ms <= 5.0`（确保按键/踩地零延迟手感）
   - `clipping_samples == 0`
   - 已生成 `sound_bank_manifest.json` 并包含 `round_robin` 与 `pitch_range`。
3. 若当前环境断网或无 `ffmpeg` 导致无法拉取开源真实录音，立即告知用户并改用完全离线的 `soundforge_generate_foley` / `soundforge_generate_weapon_sound`。
```

### Skill 2：`soundforge-cinematic-scene-scorer`（完整动作/战斗场景多轨配音导演）

```markdown
---
name: soundforge-cinematic-scene-scorer
description: 将分镜脚本、战斗镜头或时间戳动作序列转为帧级同步的 11 轨立体声电影混音母带（Master WAV + Stems），自动完成 3D 空间化、响度达标与 SoundQA 修复。
---

当用户提供一段视频分镜、武侠/奇幻/科幻打斗描述或时间戳动作表需要配音时：
1. 若不确定参数取值，先执行 `soundforge call soundforge_list_options --compact`。
2. 将每个画面节拍拆解为 `actions` 数组项，填写准确的 `action_type`、`contact_timestamp`（秒）、`velocity`（m/s）、主/次材质与摄像机相对坐标 `spatial_position`（x 左负右正、y 下负上正、z 深度米数）。
3. 务必开启 `decompose_action_phases: true`，让重击/格挡自动展开为“蓄力衣料摩擦 → 加速破风 → 接触铮鸣 → 6 层冲击”。
4. 按发布平台选择 `loudness_standard`：YouTube/B站选 `YouTube`（-14 LUFS），游戏过场选 `Game`（-18 LUFS），电影预告片选 `Film`（-24 LUFS）。
5. 将配置保存为 JSON 文件并一次性执行：
   `soundforge call soundforge_score_complete_scene --input-file <scene.json>`
6. 核验 `qa_and_repair.post_repair_qa.qa_passed == true`，向用户汇报母带路径、导出分轨列表及实测 LUFS / True Peak。
```

### Skill 3：`soundforge-hybrid-vault-director`（真实素材库叠层、真实 IR 与 Boss 大招配方）

```markdown
---
name: soundforge-hybrid-vault-director
description: 搭建本地真实 WAV 拟音库与真实空间 IR 库，执行多层素材变调/倒放/扫频叠层、接入外部 AI 干声，或一键渲染 5 维电影级大招配方。
---

当用户希望用真实录音素材、真实空间混响（IR）或外部 AI 干声制作 3A/电影级复合音效时：
1. 若用户还没有整理素材目录，先执行：
   `soundforge call soundforge_bootstrap_vault_layout --input '{"base_dir": "./my_vault"}'`
2. 若用户已有本地 WAV 目录，先用 `soundforge_inspect_sample_vault` 扫描获取每个文件的真实路径、时长与频谱质心。
3. 制作复合多层音效时调用 `soundforge_load_and_layer_samples`，善用电影后期技巧：
   - 爆裂前吸气声：`reverse: true` + `sweep_start_hz: 480` → `sweep_end_hz: 5600`
   - 低频增重层：`pitch_semitones: -7` ~ `-9` 搭配 `pitch_mode: "resample"` + `lowpass_hz: 400`
   - 扑面热浪/掠过感：`sweep_curve: "bell"`
4. 制作巨龙/火焰大招时，直接调用 `soundforge_render_cinematic_recipe`（`dragon_breath` 或 `fire_breath`），开启 `hard_vacuum_ms: 75` 与 `enable_env_interactions: true`。
```

### Skill 4：`soundforge-audio-qa-engineer`（参考音频反演与 14 项 SoundQA 质检）

```markdown
---
name: soundforge-audio-qa-engineer
description: 零波形克隆分析参考 WAV 声学特征以反演物理合成参数，或对时间轴执行 14 项 SoundQA 质检与自动热修复。
---

当用户提供参考音效文件希望“做出类似质感”，或需要检查工程音频质量时：
1. 执行 `soundforge call soundforge_match_reference_audio --input '{"wav_path": "<参考文件.wav>"}'`，获取频谱质心、峰值因子与 1D Wasserstein 推荐材质/速度参数（100% 版权合规，不做波形克隆）。
2. 若用户需要给外部 Text-to-Audio 模型写专业提示词，调用 `soundforge_build_sound_prompt` 生成结构化声音设计表。
3. 在同一 Python 进程内连续调用多个 `soundforge_generate_*` 后，导出前必须调用 `soundforge_validate_and_repair_timeline`（`{"auto_repair": true}`）确保零削波、零首尾爆音且响度达标。
```

---

## 测试验证

```bash
pip install -e ".[dev]"
pytest -v
```

## 开源协议

本项目基于 **MIT License** 开源，详见 [LICENSE](LICENSE)。
