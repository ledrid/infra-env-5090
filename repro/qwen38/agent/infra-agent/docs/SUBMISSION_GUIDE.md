# 开发复核包使用说明

本包用于复核自主研发过程和准备后续边端适配。正式模型与边端设备尚未公布，不能直接当作最终验收通过的作品。完整状态见 `SUBMISSION_STATUS.json`，技术报告见 `agent/docs/TECHNICAL_REPORT.md`。

## 1. 校验与查看证据

解压后先校验全部列入清单的文件：

```bash
python -c 'import sys;sys.path.insert(0,"agent/deployment");from bundle_integrity import verify;print(verify("."))'
```

`evidence/agent-autonomous/` 为真实的两轮自主修改与 KEEP/DISCARD 记录；`evidence/release-regression/` 为后续60次正确性检查及 NOT_RELEASED 结论。每个 review.tar.gz 带独立校验记录。API 协议测试属于本机 fixture 测试，不是另一次真实 GPU 自主优化。

## 2. 准备全新工作目录

以下是已知 BW 开发条件下的模板。基础镜像需提供 Ubuntu22.04、Python3.11、Torch2.9.0/DTK26.04、gfx936 驱动、GCC/G++、CMake、Ninja、Git、Transformers、NumPy；包内 wheels 不包含 Torch、设备驱动和全部基础镜像。其他平台需适配后重新验证。

```bash
export INFINILM_WORK_ROOT=/data/contest-work
export INFINILM_SOURCE="$INFINILM_WORK_ROOT/InfiniLM"
export INFINILM_SCRATCH_ROOT=/data/contest-scratch
export INFINILM_VENV=/data/contest-env
export INFINILM_INSTALL_PREFIX="$INFINILM_WORK_ROOT/prefix"
python agent/deployment/prepare_workspace.py --bundle . \
  --workspace "$INFINILM_WORK_ROOT" --engine-state baseline --check
python agent/deployment/prepare_workspace.py --bundle . \
  --workspace "$INFINILM_WORK_ROOT" --engine-state baseline
bash agent/deployment/bootstrap_agent.sh "$INFINILM_VENV"
bash "$INFINILM_WORK_ROOT/build_infinilm.sh" all
```

目标工作目录必须不存在，脚本不会覆盖已有工作。`original` 不加开发补丁；`baseline` 仅加已有起始基线；`candidate` 依次加 base.patch 和自主 Agent 的 agent.patch。重跑自主研发应从 baseline 开始；重建已有候选用 candidate。不要将已有候选预置后再宣称它是本次新生成的优化。

完整原生构建脚本沿用已验证的 BW 构建流程，并将目录改为环境配置；新目录/镜像下仍须重新执行构建测试。本包不会安装 GPU 驱动、自动购买算力或自动下载未知模型。

## 3. 提供并校验模型

由组委会提供最终权重和可信 SHA256 清单。当前示例清单只对应开发使用的 Qwen3-14B 固定版本。

```bash
python agent/deployment/prepare_runtime_model.py --source /data/raw-model \
  --manifest engine/development-model-manifest.json \
  --output "$INFINILM_WORK_ROOT/models/Qwen3-14B-FP32" --check
python agent/deployment/prepare_runtime_model.py --source /data/raw-model \
  --manifest engine/development-model-manifest.json \
  --output "$INFINILM_WORK_ROOT/models/Qwen3-14B-FP32"
export INFINILM_MODEL_PATH="$INFINILM_WORK_ROOT/models/Qwen3-14B-FP32"
```

脚本只在校验通过后创建新的 FP32 配置视图，由加载器转换权重；不会修改源权重。最终指定其他精度时，当前验收器会拒绝，需要先完成对应精度的参考和误差门槛适配。

## 4. 配置代码模型服务

代码模型与被优化的推理模型是两个角色。提供符合规则的真实代码模型端点，或用 `deployment/planner-service.example.json` 配置服务进程并通过 `start_model_service.py --command-config ...` 启动。该命令模板不内置或安装某个模型服务框架。性能测试时，代码模型服务应使用独立资源，避免占用同一测试 GPU。

```bash
export AGENT_API_BASE=https://your-approved-service.example/v1
export AGENT_CODE_MODEL=your-approved-code-model
read -rs AGENT_API_KEY
export AGENT_API_KEY
source "$INFINILM_WORK_ROOT/activate.sh"
python "$INFINILM_WORK_ROOT/infra-agent/run_agent.py" \
  --config "$INFINILM_WORK_ROOT/infra-agent/profiles/portable-local.example.json" --show-config
python "$INFINILM_WORK_ROOT/infra-agent/deployment/doctor.py" \
  --config "$INFINILM_WORK_ROOT/infra-agent/profiles/portable-local.example.json" --on-target
```

API base 不包含密钥、用户名或查询参数；远程端点使用 HTTPS，本机端点可用127.0.0.1。profile 只记录密钥环境变量名。服务支持 JSON Schema 时用 json_schema；仅支持 JSON 模式时显式改为 json_object，仍保留本地方案验证。代码模型须容纳实际源码上下文；字符数限制不是 tokenizer 的 token 限制。doctor 检查配置和依赖存在性，不会宣称已验证真实服务连接或 GPU 整链路。

## 5. 执行自主优化

```bash
bash "$INFINILM_WORK_ROOT/infra-agent/run.sh" \
  --config "$INFINILM_WORK_ROOT/infra-agent/profiles/portable-local.example.json" \
  --task "$INFINILM_WORK_ROOT/infra-agent/task.feedback-regression.json"
```

服务配置或凭据缺失时会在启动 GPU 测试之前失败。Linux 本机模式通过相同的 worker 协议执行，不依赖 Windows 控制器或 SSH；真实代码模型服务尚待接入后做完整实测。已有 Windows + Codex CLI + SSH 模式仍可使用 `run.ps1`，也支持 `-ConfigFile` 指定 SSH 部署 profile。

任务固定测试负载与门槛。换模型、目标或硬件时应新建任务，不在看到失败结果后调整门槛来把 DISCARD 改成 KEEP。所有结果保存在控制器 runs/ 与目标工作目录 infra-agent/runs/；记录中可区分执行模式及规划服务。

## 6. 启动推理服务及边端验收

`deployment/start_model_service.py --inference-profile ... --source <已验证源码>` 启动对应 InfiniLM 服务，默认仅绑定127.0.0.1，并与原生测试共用 GPU 锁。先加 `--check` 检查配置。不要让服务与性能测试并行争用测试卡。

正式边端验收需填完 `deployment/edge-target.pending.json` 中尚未公布的条件。对同一设备、模型、精度、输入/输出长度和批量，重新构建、生成参考并测量；保留原始重复、进程导入路径、编译库哈希、实际算子与 GPU 时间线。没有通过统一正确性门槛的结果不计有效性能。

当前通用发布入口仍使用此前 GateUp 版本。自主分块注意力在开发任务中曾 KEEP，但扩展发布回归未达门槛，不能把它标为已正式部署的通用版本。
