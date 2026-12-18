# Qwen3.8-27B 部署与优化

Agent 源码在 `agent/infra-agent`，5090 候选源码和补丁在 `optimization`，构建和验证入口在 `deployment`。W4 边端部署状态在 `agent/infra-agent/deployment/edge-target.pending.json`。

离线资产按 `deployment/offline-assets.sha256` 单独获取。模型权重按部署配置记录的版本另行准备。复用已有验证环境时，按 `deployment/复现说明.md` 运行。部分 W4 脚本引用的源码更新包随离线部署资产提供。
