---
name: seu-aitp
description: 东南大学科维德 AITP 训推平台（aicloud.seu.edu.cn）的实验部署和故障排查。用户要求在东大 AITP 上从零准备代码、数据与昇腾环境，经 Notebook SSH 或任务流训练、断点恢复、检查 NPU、取回结果，或定位迁移资产时使用。仅涉及原 ModelMate 平台或普通本地 PyTorch 问题时无需调用。
---

# 东南大学科维德 AITP

先确定目标项目、实验入口、所需设备和验收标准。已有项目优先读该项目说明、配置与依赖，沿用其训练、评测和分布式语义。只有用户想做全链路小测试或明确同意替代数据时才用内置手写数字。用户只要排查、检查或准备方案时，保持该范围。新会话从实际配置、平台和运行目录恢复上下文，历史端口、授权、算力和错误都可能变化。

## 快速开始

在工作目录用 Windows PowerShell 和 Python 3.10+。以本文件所在目录为技能根，不依赖用户的当前目录。脚本带 `-B` 避免产生缓存。先确认目标再用与它匹配的 SSH 配置。命令分别执行并检查 `$LASTEXITCODE`，失败先诊断。

```powershell
$skillRoot = Join-Path $HOME '.codex\skills\seu-aitp'
$target = Join-Path $HOME '.config\seu-aitp\target.json'
$tool = Join-Path $skillRoot 'scripts\aitp.py'
$job = Join-Path (Get-Location) ('aitp-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python.exe -B $tool --help
```

- **只读核查或首次接入**。读 [接入和存储](references/access.md)，核对用户授权的独立连接配置。`python.exe -B $tool --profile $target probe` 检查 Notebook、用户、挂载、依赖和设备节点，不申请资源。需要验证已分配的单卡计算时运行 `probe --cards 1`。连接失败不等于训练失败，先查原任务与文件。
- **从零部署、已有项目或恢复**。读 [部署和结果验收](references/experiment.md)。内置单卡小实验用 `python.exe -B $tool --profile $target build $job --device npu`。省略 `--profile` 时只生成使用示例路径和镜像的离线演示包。构建会生成独立的脚本、数据、摘要、ZIP 和任务流参数。真实实验用项目适配器和明确的上传清单。保留 `job.json`，以它的工作目录和实验编号续接。
- **选择执行方式**。Notebook 已分配所需资源且用户要直接 SSH 时，按实验指南上传、后台启动一次、轮询、取回。常规 SSH 操作无需桌面控制。长训、资源排队、八卡、任务流报错时读 [任务流与长训](references/pipeline.md)。可用 CPU Notebook 传文件，单独在任务流申请 NPU。提交同一实验时只选一个执行入口。
- **没有在线连接时**。照常完成可做的代码适配、离线验证和打包。可经学校文件管理传输，使用已授权的平台会话核对运行实例。涉及重新登录、授权公钥或分配资源时遵循当前请求，明确剩余依赖。切勿将本地复验、生成参数或提交成功写成已完成远程训练。

## 验收与交接

遇到断线、超时或平台 Error，先按已有实验编号查运行实例、最新 attempt 和检查点。上传或启动结果未知时不重复提交。已有活动作业时继续跟进原作业。训练完成后保留配置、输入和启动脚本摘要、设备与版本、时间、日志、评估、断点及可复算的模型证据。

分别报告训练进程与产物、设备证据、平台最终状态。例如 main 退出 0、wait 退出 1 时，可能出现个人卷结果有效而平台归档失败。不能从模型文件存在推断工作流成功，也不能从平台 Error 推断需要重训。给出本地和远端路径、作业 ID、未通过环节及原实验继续执行的命令。一次小实验不能证明八卡吞吐、长期稳定性或科学结论。

内置手写数字数据由 E. Alpaydin 和 C. Kaynak 提供，来自 [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。样例使用 scikit-learn 的子集，将图像归一化并重新分层切分。处理方法和原始索引详见 [split.json](assets/digits/split.json)。
