# InfiniLM 自主优化 Agent：多轮反馈闭环

输入任务 JSON，代码模型自主分析源码并生成真实补丁；BW 执行器自动编译、验证 Prefill 与连续 Decode 的正确性，测量性能，并决定 KEEP 或 DISCARD。没有预置候选补丁，也不承诺每次优化都有收益。

## 当前部署方式

- 既有 Windows 控制器通过 Codex CLI 决策，BW 服务器执行原生构建和模型测试；该方式已有真实两轮闭环证据。
- 新增 Linux 本机控制和兼容 Chat Completions 的代码模型接口，可通过 profile 配置工作目录、仓库、模型及服务。真实 API 代码模型整链路尚待接入，不能把协议 fixture 测试当作实测。
- 最终组委会指定模型、精度和边端设备尚未公布，目前交付的是开发复核包。说明见[部署与复现](docs/SUBMISSION_GUIDE.md)、[技术报告](docs/TECHNICAL_REPORT.md)、[赛题对应表](docs/REQUIREMENTS_STATUS.md)。
- 源码会作为上下文提供给代码模型。账号令牌留在本机，SSH 密码只在内存中使用，不保存到项目、任务或实验文件。

## 启动

在本机 VS Code 的 PowerShell 终端运行（不是 BW 的 Linux 终端）：

```powershell
cd G:\infra\agent赛题\code\infra-agent
.\run.ps1
```

按提示输入 BW SSH 密码。现有环境已经有 Codex 登录；其他机器需安装 Codex CLI、登录，并安装 requirements.txt。当前机器可复用 offline-tools/ssh-client 下的 Paramiko。

先检查 SSH 登录、暂不启动实验：

```powershell
.\run.ps1 -CheckSsh
```

看到 SSH_LOGIN_OK 表示登录成功。密码输入不会显示字符；认证失败时最多允许输入3次。请使用服务器控制台提供的 SSH 密码；程序会显示实际使用的账号和端口，且不会保存密码。认证失败时不会创建新的实验目录或改写 latest-run.json。

默认 SSH 账号和端口沿用当前服务器配置。SSH 经过本机 127.0.0.1:7897 代理；直连时可执行：

```powershell
python run_agent.py --task task.example.json --proxy ""
```

程序会把执行器上传至 /root/private_data/infinilm-work/infra-agent，并打印 LOCAL_RUN 和 REMOTE_RUN。不会自动创建定时任务。

## 修改任务

编辑 task.example.json：goal 控制优化目标；allowed_files 控制可修改源码；cases、output_tokens 固定测量负载。当前默认 Qwen3-14B FP32、TP=2，输入512、batch1、输出32，并对参考模型检查32个 Token 与 Prefill logits。tp 参数会传入实际测试引擎；计时等待所有参与的 HIP 设备。

控制器优化TTFT并限制Decode ITL回退。`target_cases`可指定需要获得收益的case，其余`cases`只要求不回退超过`maximum_ttft_regression`；省略target_cases则所有case都必须获得收益。更换为吞吐、显存等目标时，需要同时实现对应验收函数，不能只改goal文本。

必要源码与基线数据直接写入模型输入；模型的shell、多Agent功能关闭。模型可返回`read_files`请求快照中的源码或日志、`propose_patch`提出逐字替换，或`stop`说明没有可辩护的新候选。读取仅限csrc/、sdk/、evidence/、history/，支持`path#L100-L200`，不授予任意文件或服务器shell访问。每轮最多6次模型调用，每次最多6个文件，单文件回复最多64KiB；还受总上下文和时间预算限制。

文件索引优先保留历史反馈和GPU证据路径；此前补丁及GPU测量负载也直接提供给模型，避免庞大的SDK目录遮住关键证据。若某个请求路径不存在，错误会反馈给下一次模型调用。

补丁仅允许已有csrc C++文件，最多8次替换、500行变更。**DISCARD、补丁/编译/候选正确性失败后继续反馈并尝试；KEEP后以已接受版本作为新incumbent继续。** 最多max_attempts次候选，或模型明确停止。后续失败不会覆盖此前最佳版本。每轮重新生成源码上下文，第二轮起在候选测量前刷新incumbent基线，再做前后对照。

experiment-memory.jsonl记录失败门槛、补丁指纹与所属基线；相同源码、硬件、负载、验收条件下的相同补丁会跳过构建。基线漂移导致的失效允许重测，不能作为代码变慢的证据。旧模型、不同输入形状或不同编译库的算子记录会标为不可用于当前case；GPU证据也检查模型、TP与扩展哈希。

若模型连接等基础设施问题导致任务中断，基线已完成时可恢复（任务、生产版本与incumbent均须保持一致）。已提交outcome的轮次保留，未完成的轮次归档后重做；会检查此前KEEP版本及active指针，防止覆盖其他任务的新版本：

```powershell
.\run.ps1 -Resume 20261207T073628.120923Z
```

替换为实际运行 ID。程序保留旧模型日志与失败记录，复用已完成的基线；最后仍会重新测量基线，漂移过大时放弃候选。

## 自动验收

1. 保存源码、Python、原生库的哈希，复制独立基线与候选目录。
2. 先运行基线：Transformers FP32 参考 -> InfiniLM 数值/Token 检查 -> warmup -> 多次性能测量。
3. 模型生成补丁，执行器检查允许路径、唯一 old 文本并生成统一 diff。
4. 用现有 Xmake / ABI1 / release 配置原生编译，安装到候选自己的 python 目录。
5. 在独立进程中验证实际加载的 Python 包、扩展库与 runtime 库路径、哈希，防止误测旧版本。
6. 对候选执行同样的正确性与性能测试，再测一次当轮保留版本的基线。
7. 目标case的TTFT相对前后两个基线均改善至少5%，且超过基线内部极差比例；回归case的TTFT回退不超过其门槛；所有case的Decode ITL回退不超过3%；前后基线TTFT/Decode ITL漂移均不超过5%，才KEEP。阈值由任务显式配置；波动太大时保守DISCARD并标记baseline_drift，不自动宣称补丁无效。
8. 最后校验原始部署与实验基线的源码/库未被修改。

正确性沿用 benchmark_qwen_sweep.py 的门槛：末位置 logits 最大绝对误差≤0.25、相对L2≤0.01，连续32个贪心 Token 完全一致。不会自动放宽门槛、换精度、减小实际负载或修改评测脚本。性能测量显式关闭算子详细日志，并使用同一 GPU 锁串行执行。

KEEP 会原子更新服务器 infra-agent/active.json，后续 Agent 任务从该已通过版本继续。不会替换当前全局 InfiniLM 安装。DISCARD 保留实验材料便于复核，但不会更新 active.json。运行中的原始服务安装不受修改；测试期间 GPU 锁仅能约束使用相同锁的脚本。

## 查看结果

本机：runs/<UTC时间>/。服务器：/root/private_data/infinilm-work/infra-agent/runs/<UTC时间>/。

- task.json：原始目标与测量条件。
- attempt-*/context/：本机供模型分析的源码快照、既有算子记录和当轮基线结果；服务器保留context.tar.gz。
- attempt-*/model-round-*/prompt.txt、model-events.jsonl、proposal.json：每次模型调用的输入、事件和输出；attempt-*/proposal.json为当轮最终方案。
- attempt-*/changes.patch、patch_manifest.json：真实代码差异及前后哈希。
- attempt-*/configure.log、build.log、build_result.json：原生构建证据。
- attempt-*/candidate_result.json：数值检查、Token 对比、性能数据和实际加载库的证据。
- baseline_before.json、attempt-*/baseline_before.json、baseline_after.json：初始与各轮前后基线。
- verdict.json：自动 KEEP/DISCARD 结果及各个门槛的计算值。
- REPORT.md：便于阅读的构建、正确性、性能及自动决定报告。
- events.jsonl、state.json、failure.json：状态、进度与失败原因。
- attempt-*/outcome.json：每轮结果，作为下一轮性能/失败反馈及恢复日志。
- attempt-*/model-round-*/reads.json：实际请求的证据与读取错误。
- experiment-memory.jsonl：服务器上的跨实验补丁记忆，按基线、硬件、负载和门槛隔离。

详细每次测量、原始 Token 与延迟保存在服务器 baseline-before/measurements 和 attempt-001/candidate-test/measurements 中。

程序可读取已采集且版本匹配的GPU诊断；尚未自动发起新profiler采集、新HIP kernel构建、跨硬件搜索或长期无人值守服务。

本机验证编排逻辑（不代替真实GPU验收）：`python -m unittest test_feedback_loop -v`。真实双卡回归任务示例为task.feedback-regression.json，目标1×512并保护已通过的1×128优化。

```powershell
.\run.ps1 -TaskFile .\task.feedback-regression.json
```

服务器须先开机并能通过SSH连接。一次任务达到max_attempts或模型主动停止后结束；脚本本身不会操作云平台关机，使用完需在控制台关机节费。

## 保留候选后的发布回归

Agent的KEEP只代表通过任务中列明的case。切换通用优化入口之前，使用`offline-tools/release_retained_attention.py`验证分块注意力的完整适用范围：512/768/1024、相邻回退形状、批量、TP=1，以及多组带历史KV的Prefill。历史KV测试使用固定打乱的输入token，避免重复文本掩盖因果位置偏移问题。

发布脚本重新生成Transformers FP32参考，要求末位置logits的max_abs≤0.005、relative_L2≤1e-4及连续32个贪心token一致。无profiler的基线前测、候选、基线后测完成后，再检查目标收益、回退、漂移；全部通过才采集新版本的双卡GPU时间线和128/512输入的实际算子。

最后切换固定版本的`activate_optimized.sh`并核对该入口实际导入的extension/runtime哈希，更新诊断指针。未来Agent试验不会自行改变这个发布入口。发布过程失败会恢复已经改写的入口与指针；未通过的性能结果会标为NOT_RELEASED。服务器`results/qwen3-14b-attention-release/<时间>/`保留完整证据。

远程入口（脚本和release_policy.py须先同步到服务器）：

```bash
source /root/private_data/infinilm-work/activate.sh
python /root/private_data/infinilm-work/release_retained_attention.py \
  /root/private_data/infinilm-work/results/qwen3-14b-attention-release/<新的运行ID>
```

本机检查发布门槛：`python -m unittest test_release_policy -v`。这些测试验证覆盖完整性、数值与性能门槛，不能代替真实模型回归。

2026-12-09发布回归`20261209T050205Z`：60次整模型正确性检查通过；1×512 TTFT改善4.84%，未通过5%最低收益及7.94%本轮极差门槛，结果为NOT_RELEASED。优化运行入口继续使用此前GateUp版本；Agent已有的候选KEEP记录保留。1×768/1024分别改善5.54%/6.54%，这些收益没有用于替换原定的1×512发布目标。

## 可配置部署与打包

`run_agent.py --config <profile> --show-config`只检查并显示非密钥配置，不连接服务器或启动GPU任务。`profiles/portable-local.example.json`用于Linux本机与代码模型API；`portable-ssh.example.json`用于自选SSH服务器。CLI参数优先于profile，未指定的老参数保持兼容。API密钥只通过`api_key_env`指定的环境变量读取。

开发者在当前资料目录构建复核包：

```powershell
python build_submission.py --output G:\infra\deliverables\competition-dev-review
```

打包采用文件白名单，包含固定源码、原生补丁、构建依赖和已校验证据，不扫描或复制登录目录、.env、SSH密钥、模型权重与运行中的缓存。完整清单写入MANIFEST.json。生成目录必须不存在，避免覆盖已有复核版本。

开发复现`20261209T080041Z`已验证固定归档与补丁还原401个相同源码文件，独立重编译extension/runtime后，1×512 Prefill与连续32 token通过。该次复用现有固定SDK前缀，未重新验收全套SDK或正式边端，也不改变此前NOT_RELEASED结论。
