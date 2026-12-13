# seu-aitp

面向东南大学科维德 AITP 用户的 Codex Skill。通过 Notebook SSH 部署训练代码与数据，或生成平台自定义镜像任务的启动参数。训练结束后，可以取回模型、验证预测，并分别检查训练进程和平台任务流的状态。

[安装入口](skills/seu-aitp/SKILL.md) · [配置 SSH 和存储](skills/seu-aitp/references/access.md) · [部署已有项目](skills/seu-aitp/references/experiment.md) · [填写任务流与排查归档](skills/seu-aitp/references/pipeline.md)

## 安装

在 PowerShell 中执行以下命令。已安装同名技能时，先对比并备份自己的配置。此示例不会覆盖已有目录。

```powershell
git clone https://github.com/ligoldfish/seu-aitp.git
if ($LASTEXITCODE -ne 0) { throw '克隆失败' }
$skills = Join-Path $HOME '.codex\skills'
$dest = Join-Path $skills 'seu-aitp'
if (Test-Path -LiteralPath $dest) { throw '已有同名技能，请先核对版本' }
New-Item -ItemType Directory -Path $skills -Force | Out-Null
Copy-Item -LiteralPath '.\seu-aitp\skills\seu-aitp' -Destination $dest -Recurse
```

如果自己设置了 CODEX_HOME，将技能放到对应的 skills 目录。打开新会话，例如这样使用。

> 使用 $seu-aitp，先离线构建单卡训练示例，检查需要的镜像、数据和挂载，暂不提交任务。

> 使用 $seu-aitp，沿用当前项目的训练和评估配置，核对我提供的 Notebook，部署单卡小实验，完成后下载模型和日志并独立复验。

## 不连接学校平台也能试用

离线构建只需要 Python 3.10 或更高版本。以下命令在仓库根目录运行，自动生成独立目录，无需校内账号或 NPU。

```powershell
$tool = '.\skills\seu-aitp\scripts\aitp.py'
$job = Join-Path (Get-Location) ('demo-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python.exe -B $tool build $job --device npu --mode first
if ($LASTEXITCODE -ne 0) { throw '构建失败' }
python.exe -B $tool args $job --mode finish
```

首次命令生成 `payload/`、输入摘要、部署 ZIP、`job.json` 和 `pipeline-args.json`。第二条命令打印相同实验的续训参数。未提供 `--profile` 时，路径和镜像使用演示值，不能直接提交。安装 PyTorch 和 NumPy 后还可按[本地 CPU 演练](skills/seu-aitp/references/experiment.md#只有本地环境时的双进程验证)验证断点恢复。

## 部署到真实项目

按[接入说明](skills/seu-aitp/references/access.md)在仓库外新建配置。使用本机 OpenSSH 客户端和 SFTP。远端需要 Bash、flock、sha256sum、Python、PyTorch 和 NumPy。昇腾环境还需匹配的 torch_npu 和 CANN。请先检查镜像中的环境激活路径。

```powershell
$target = Join-Path $HOME '.config\seu-aitp\target.json'
$job = Join-Path (Get-Location) ('aitp-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python.exe -B $tool --profile $target probe
if ($LASTEXITCODE -ne 0) { throw '请先核对连接和挂载' }
python.exe -B $tool --profile $target build $job --device npu
```

每步确认输出后再执行下一步。所有远端子命令均使用 `python.exe -B $tool --profile $target` 作为前缀。

| 子命令 | 用途 |
|---|---|
| `upload $job` | 传输到专用版本目录并校验文件 |
| `start $job` | 在已经分配资源的 Notebook 后台启动一次 |
| `status $job` | 查看共享目录中的进度、退出码和日志 |
| `collect $job` | 下载并复验已完成的内置样例 |
| `start $job --resume` | 确认原进程结束且检查点有效后恢复训练 |

使用**平台任务流**时，上传后将 `pipeline-args.json` 用于自定义镜像节点，在平台提交一次，跳过 Notebook 的 `start`。工具不会自动申请资源或点击提交。自有训练项目参见[通用启动脚本](skills/seu-aitp/assets/project/start.sh)及[适配说明](skills/seu-aitp/references/experiment.md)。

内置实验支持 CPU 或一张昇腾 NPU，默认在第 8 轮保存后换进程恢复到第 25 轮。多卡和跨容器恢复需要针对实际项目单独验证。训练进程成功时，平台仍可能在归档阶段报错。重提之前先检查已有模型与日志。

## 数据来源

示例使用 E. Alpaydin 和 C. Kaynak 的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)（1998，UCI Machine Learning Repository），数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。从 scikit-learn 的 `load_digits` 取得 1,797 个样本，将像素除以 16 后按类别分层切分为 1,257 / 270 / 270。详见[样本索引及摘要](skills/seu-aitp/assets/digits/split.json)。该划分用于验证部署流程，未保证书写者隔离。

本项目为用户维护的工具。校内服务入口、配额、权限和镜像以实际平台为准。请勿在公开仓库或反馈中提交账号、SSH 配置、凭据、内部地址和实验日志。
