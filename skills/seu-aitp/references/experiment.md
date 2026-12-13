# 部署、运行和复验

下文沿用 SKILL.md 中的 `$tool`、`$target`、`$job` 和 `$skillRoot`。每个作业保存一个独立的本地目录。后续会话把 `$job` 设为已有目录的绝对路径，先看 `job.json`，不要用新时间戳替代原作业。先按 [接入说明](access.md) 配置 `$target`。只在本机离线试用时，可以在 build 和 args 时都省略 `--profile $target`。演示包带有占位路径和镜像，正式上传前用真实配置重新构建。

## 1. 准备一个可重复执行的版本

**内置小实验。** 只选一条命令。单卡样例需要恰好一张可见昇腾卡，CPU 样例可用于最低成本的流程测试。两者均使用现成的 PyTorch、NumPy，NPU 另需相匹配的 torch_npu、驱动及 CANN。无需远程联网。

```powershell
python.exe -B $tool --profile $target build $job --device npu
```

换成 `--device cpu` 只改变训练设备。内置训练是 64 → 128 → 10 全连接分类，使用 scikit-learn 收录的 [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) 子集，种子 42，按样本分层切分为 1257 / 270 / 270。切分索引和数据摘要在 `payload/split.json`，不代表按书写者隔离的泛化水平。默认模式 test 在同一容器第 8 轮保存后，启动第二个 Python 进程恢复至 25 轮。预期完成 250 步。结果以实际复验为准。

**已有训练仓库。** 先核对训练命令、依赖、数据版本、模型目录、评估规则和已有恢复机制。保留用户指定的训练目标。按项目实际情况在独立副本或工作目录适配以下接口。

1. 项目根下准备 `start.sh`。可复制 [通用前台启动脚本](../assets/project/start.sh) 并配套写 `run_train.sh`，或按同一约定包装已有入口。不要覆盖用户原脚本。传给 start.sh 的三个位置参数依次为设备、实验编号、模式。通用脚本管理目录、flock、日志和退出码，再按 **设备、绝对输出目录、模式** 调用 run_train.sh。后者另可读取 `AITP_RUN_DIR`、`AITP_ATTEMPT`。
2. 在 run_train.sh 使用 `set -eo pipefail`，显式激活实测环境，检查真实权重和数据索引可读，完成前台训练、评估与检查点写入。若环境匹配可复用下面的初始化段。先在获准的容器中确认这些路径。SSH 非交互式登录曾发生找不到 python 或 libc_sec.so。不要把 Notebook 的环境安装自动视为任务流镜像的一部分。
3. 使用固定的 `runs/<设备>-<编号>/`，写入 `progress.json`、完整 `last.pt`、最佳权重、指标和运行证据。为阶段输出定义完成条件。只在检查点和评估通过后写最终完成标记。保留真实项目的特定文件格式，使用分片检查点时自行实现恢复命令，内置 start --resume 会查找 last.pt。
4. 上传项目所需文件，使用相对路径和明确清单。适配器与训练脚本均需包含，禁止混入密钥、配置凭据、浏览器状态、未授权文件或无关运行记录。使用下列形式替换为实际文件名。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ms2.3_me1.0.rc2_py310
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

```powershell
python.exe -B $tool --profile $target build $job --device npu --source .\project --run exp-001 --mode train --files start.sh run_train.sh src/train.py configs/main.yaml data/index.json
```

用 `--image` 指定项目实际可用的校内镜像。大模型及数据优先复用用户已授权的持久化目录。新数据单独分片传输，检查文件大小、摘要、样本数、划分交集和读取权限。内置工具面向小型代码包和结果，在上传、下载、校验阶段分别有限时。大文件改用能续传的校内渠道，训练前核验总清单。不要把数据来源或迁移路径当作已就绪的文件。

### 只有本地环境时的双进程验证

选用已安装 PyTorch 和 NumPy 的 Python 环境。只在需要本地验证时使用，独立于 Notebook 和调度器。在新的临时目录运行同一份内置脚本，不改部署包或远端记录。如果 `$job` 计划申请 NPU，也要明确本测试只在本机 CPU 运行。

```powershell
$py = (Get-Command python.exe -ErrorAction Stop).Source
$data = Join-Path $job 'payload'
$trial = Join-Path ([IO.Path]::GetTempPath()) ('cpu-' + [guid]::NewGuid().ToString('N'))
$training = @('-B',(Join-Path $data 'train.py'),'--input-dir',$data,'--run-dir',$trial,'--device','cpu')
& $py @training --stop-after-epoch 8
if ($LASTEXITCODE -ne 0) { throw '第一个进程未通过' }
$state = Get-Content -LiteralPath (Join-Path $trial 'progress.json') -Raw | ConvertFrom-Json
if ($state.epoch -ne 8 -or $state.status -ne 'paused') { throw '未按计划暂停' }
& $py @training
if ($LASTEXITCODE -ne 0) { throw '恢复训练失败' }
& $py -B (Join-Path $data 'verify.py') $trial
if ($LASTEXITCODE -ne 0) { throw '独立推理失败' }
& $py -B (Join-Path $data 'report.py') $trial
if ($LASTEXITCODE -ne 0) { throw '生成报告失败' }
Get-Content -LiteralPath (Join-Path $trial 'progress.json')
```

核对 completed、resumed_from_epoch 8、epoch 25、steps 250 及复算差异为零。该路径仅验证 Python 程序，不产生 Linux 启动脚本的 attempt 记录或证明跨容器恢复。

## 2. 发布文件

`build` 在全新本地目录生成 `payload/`、`job.json`、`pipeline-args.json` 和含顶层版本目录的 ZIP。脚本统一 Python 和 Shell 为 LF。新版本换目录重新构建，打包后改内容会被拒绝。仅构建不联网。先检查包清单和任务参数。

```powershell
Get-Content -LiteralPath (Join-Path $job 'job.json') -Encoding UTF8
python.exe -B $tool --profile $target args $job
python.exe -B $tool --profile $target upload $job
```

仅在当前请求包含部署且 Notebook 身份、持久化挂载均已核实后上传。upload 用 SFTP 传输，再在远端执行 SHA-256 核对与 Bash 语法检查，成功显示 BUNDLE_OK。已有同名目录只核验，不覆盖。中断后先核查具体缺失文件，使用新的部署版本或定向修复。正式运行时确认没有旧实验抢写同一路径。

SSH 不可用时，若已获授权，可通过[文件管理](https://aicloud.seu.edu.cn/frontend/data/user_data/filemanage)在 Home 创建 `job.json` 指定的版本目录，传入 payload 的内容并保留相对结构，或用平台支持的解压方式展开 ZIP。确认 `workdir/start.sh` 和 `input.sha256` 可读。仅上传压缩包不会自动完成部署。

## 3. 选择一个运行入口

- **平台任务流**。按 [任务流指南](pipeline.md) 在自定义镜像中粘贴参数并提交一次。不要再运行下面的 start。任务容器会在共享目录创建结果，可从已连接的 Notebook 查状态。
- **Notebook**。确认资源可用、无同编号作业。单卡时用 `python.exe -B $tool --profile $target probe --cards 1` 验证小矩阵前后向。CPU 只运行普通 probe。用户要求执行后运行第一条，后续使用第二条查询，不重启。

```powershell
python.exe -B $tool --profile $target start $job
python.exe -B $tool --profile $target status $job
```

start 使用 nohup 并断开 SSH，输出的 PID 只代表已发起启动。保留本地 job 目录和远程启动日志路径。轮询间隔按运行时长选择，小任务可先等约 10 秒。优先核对最新 `attempt-*/status`、`task.log`、`progress.json`、checkpoint 和是否仍有活动进程。状态未知不能据此认定成功、失败或重启。没有 attempt 时查 `launcher-*.log`。断开 VPN 通常影响本地观察，停止容器会中止训练。

需要续训时确认原任务已经停止，检查 last.pt 来源、脚本与数据摘要、环境和设备。新进程使用原目录。执行 `python.exe -B $tool --profile $target start $job --resume`，test 或 first 将转成 finish。默认 train 遇到可信 last.pt 需由项目代码实际加载。不要对已完成的试验重复训练。内置示例独立重提 first 后切 finish 的做法见任务流指南。

## 4. 收集与验收

- 内置样例在最新 attempt 状态为 0 且 progress 为 completed 后执行 `python.exe -B $tool --profile $target collect $job`。下载后核对输入摘要、13 个输出、训练设备、恢复轮次和 NumPy 推理，打开报告 `$job\runs\<设备>-<编号>\report.html`。本地需 NumPy。first 只有部分结果，等 finish 完成后再用 collect。
- 项目用 `python.exe -B $tool --profile $target collect $job --take progress.json metrics.json`，按实际情况补充具体文件名、日志和模型摘要。工具校验传输，另行核对项目评测、权重、步数与各阶段状态。多 GB 模型可留在持久卷并记录摘要及路径。
- 没有 SSH 时可用平台文件管理取回完整目录，保留原层级。复核已有手写数字结果时，传入原 `cpu-...` 或 `npu-...` 目录，校验程序不会写入原始证据。仅在对应 bundle 可用时提供 `--manifest`。本地 `platform.json` 是历史记录，独立查询平台实际状态。

```powershell
python.exe -B (Join-Path $skillRoot 'scripts\check_run.py') $runDir --manifest (Join-Path $job 'payload\input.sha256')
```

复验旧实验时指定该版本部署时生成的清单。新版本的代码、数据或报告模板可能已更改，请勿用新清单验收历史结果。

`resume_evidence` 区分同一容器的双进程与两个 attempt 的摘要及主机对照。缺失成对证据时只报告已有的训练结果，核验不同 Pod 仍需用平台记录。脚本成功退出仅表示本地验收通过，另查 `platform_recorded_phase` 和本次工作流实际状态。

性能报告需说明时间窗口、采样频率、训练计时和初始化开销。短训练可能落在监控采样点之间。读 environment.json 中输入、输出、损失、权重和梯度设备，核对非零权重更新、PID 及 NPU 记录。必要时另做带 profiler 的短复跑并标明额外开销。历史持续负载对照的利用率不能算作原实验利用率。
