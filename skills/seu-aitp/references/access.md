# 连接 Notebook 与确认存储

在[在线开发 → Notebook](https://aicloud.seu.edu.cn/frontend/dev/dev_online/notebook)核对目标项目、实例名、状态、可用期限和 SSH 入口。校外先确认学校提供的网络访问方式可用。网页可访问与 SSH 端口可用需要分别验证。仅做本地样例时可以跳过本页。

## 获取当前实例的信息

1. 优先使用平台给出的 SSH 连接说明。如果页面提供 Pod 详情，查看指定实例的 `SERVICE_EXTERNAL_IP` 和 `SSH_PORT` 即可。不要导出完整环境。Pod IP、ClusterIP、节点地址和内部端口都不能单独证明本地可直连。
2. 在已认证的 Notebook 终端核实 `hostname`、`id -un`、`pwd -P` 和 `df -PT .`。检查 `/mnt/<账号>` 的实际挂载和可写性。若它落在容器根目录的 overlay 上，先核对平台存储。共享文件系统容量不代表个人配额。
3. 从学校可信渠道取得服务器主机公钥和指纹。例如，在实例终端用 `ssh-keygen -E sha256 -lf /etc/ssh/ssh_host_ed25519_key.pub` 核对指纹。按 OpenSSH 格式把核对过的主机公钥存入专用 known_hosts。默认端口使用主机名，非默认端口使用 `[主机名]:端口`。指纹发生变化时重新核对。相同镜像可能共用主机密钥，仍要校验实例名和用户。
4. 使用已获授权的专用密钥。需要新授权时，按校方方式仅向目标账号添加客户端公钥，保留原有授权。不要在仓库、聊天或 issue 中提交私钥、密码、Cookie、令牌和原始连接配置。

## 保存本机配置

使用单独的 OpenSSH 配置文件。以下只是字段示意，先替换尖括号内的值。路径中出现空格时用双引号。路径和账号均由使用者自己确认。

```sshconfig
Host aitp-notebook
    HostName <平台提供的外部主机名>
    Port <平台分配的SSH端口>
    User <登录用户>
    IdentityFile ~/.ssh/<专用私钥文件名>
    UserKnownHostsFile ~/.ssh/known_hosts_aitp
    StrictHostKeyChecking yes
    IdentitiesOnly yes
    BatchMode yes
    ForwardAgent no
```

在仓库外将下面的 JSON 保存为 `~/.config/seu-aitp/target.json`。Windows 可使用正斜杠绝对路径。将全部示例字段换成自己的实际值。

```json
{
  "config": "~/.ssh/config_aitp",
  "alias": "aitp-notebook",
  "pod": "<当前实例的hostname>",
  "user": "<登录用户>",
  "workspace": "/mnt/<个人账号>",
  "image": "<当前项目有权使用的完整镜像名和标签>"
}
```

只有构建任务流参数时，需要 workspace 和 image 两项即可。镜像也可通过 build 的 `--image` 指定。SSH 操作还需 config、alias、pod 和 user。只读取自己确认过的配置。配置指定传输目标，`--device` 指定训练设备。

```powershell
$target = Join-Path $HOME '.config\seu-aitp\target.json'
python.exe -B $tool --profile $target probe
```

`--profile` 必须位于子命令前面。probe 检查当前 SSH 身份、工作区、可用工具和 Python 包，不会创建实例。预检及数字样例默认尝试加载镜像中的 Conda 环境与昇腾工具包。镜像不同请按[实验指南](experiment.md)核对路径及环境名。用新实例时重新查证外部入口、主机身份和挂载，保留原实验目录。

## 断连与迁移

- 端口关闭、超时或状态 unknown 时先核对校园网络、Notebook 是否仍存活、可用期限与端口映射。若 VPN 和本地代理有冲突，按校方要求核对分流，无需为了排查自动改路由、重置或续期。
- 公钥认证失败时检查本机公钥和目标用户的授权。实例重建后原有授权可能失效。发生断连先核对已有作业和结果，防止重复提交。
- [文件管理](https://aicloud.seu.edu.cn/frontend/data/user_data/filemanage)的 Home 可展开检查个人目录。确认同一份文件在 Notebook 和任务容器内可读，关键文件用 SHA-256 比对。
- 找不到 ModelMate 迁移资产时，分别核对个人目录、授权的额外共享盘、模型仓库和[数据集](https://aicloud.seu.edu.cn/frontend/data/media_data/dataset)。向平台确认迁移批次、项目授权、目标路径和两类容器的挂载方式。仅搜索有权访问的目录。修改挂载前先确认对运行中作业的影响。
