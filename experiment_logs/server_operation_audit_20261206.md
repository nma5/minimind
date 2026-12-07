# 服务器操作核查（2026-12-06）

范围：本聊天可见的MiniMind操作记录、项目实验日志，以及此次只读核查取得的系统包管理记录。
这不是对共享账号全部会话或所有进程的完整取证，不据此判断其他使用者的操作。

## 结论

在上述范围内，未发现助手安装/升级NVIDIA驱动、修改系统CUDA路径、重启服务器或卸载驱动模块的操作。
系统APT日志直接记录：2026-12-05的驱动升级由`/usr/bin/unattended-upgrade`发起。
这为此前故障提供了更具体的解释：系统自动升级了驱动组件，但当前仍加载旧内核模块，导致库版本不匹配。

## 只读核查证据

服务器`date -Is`返回2026-12-06T04:32:36+00:00，服务器采用UTC。
`/proc/driver/nvidia/version`显示已加载内核模块580.178.04。
`nvidia-smi`返回：

```text
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 580.196
```

`/var/log/apt/history.log`：

```text
Start-Date: 2026-12-05  06:57:55
Commandline: /usr/bin/unattended-upgrade
End-Date: 2026-12-05  06:59:51
```

该事务将nvidia-driver-580、nvidia-dkms-580、libnvidia-compute-580、nvidia-utils-580等
从580.178.04-0ubuntu0.22.04.1升级为580.196.07-0ubuntu0.22.04.1，
并安装新版nvidia-firmware-580-580.196.07。
上述开始时间按当前服务器UTC换算为香港时间2026-12-05 14:57:55。

`/var/log/dpkg.log`交叉记录：

```text
2026-12-05 06:57:55 upgrade nvidia-driver-580:amd64 580.178.04-0ubuntu0.22.04.1 580.196.07-0ubuntu0.22.04.1
2026-12-05 06:57:55 upgrade nvidia-dkms-580:amd64 580.178.04-0ubuntu0.22.04.1 580.196.07-0ubuntu0.22.04.1
2026-12-05 06:58:05 upgrade libnvidia-compute-580:amd64 580.178.04-0ubuntu0.22.04.1 580.196.07-0ubuntu0.22.04.1
2026-12-05 06:58:08 upgrade nvidia-utils-580:amd64 580.178.04-0ubuntu0.22.04.1 580.196.07-0ubuntu0.22.04.1
```

另一次自动更新事务在07:01:02移除了旧版nvidia-firmware-580-580.178.04。
专用unattended-upgrades日志权限不足，未提权读取；APT与dpkg日志足以确认上述包管理事务。
没有证据确认最初是谁配置了自动更新，不能据此归责任何人。

## 本聊天中的操作范围

- 项目文件：上传/修改MiniMind代码、测试、数据、模型权重和实验日志；创建一次Git commit。
- 计算：指定CUDA_VISIBLE_DEVICES运行自己的训练/评测；查询GPU与进程状态。
- Python依赖：2026-11-28在`/home/common/.conda/envs/lh_minimind`执行
  `/home/common/.conda/envs/lh_minimind/bin/python -m pip install tqdm`。
  终端记录为仅安装tqdm 4.70.1；本次pip show仍显示它在该环境内，Requires为空。
- 其他写入：曾写少量`/tmp`临时输出，实验工具可能写自己的缓存；不是所有写入都严格位于项目目录。
- 探查：曾只读列目录及查找仓库/环境，未修改发现的其他项目。
- 未发现执行：sudo、apt安装/升级、ubuntu-drivers、NVIDIA.run安装器、DKMS安装、
  modprobe/rmmod、重启、系统库替换、持久化修改LD_LIBRARY_PATH或系统CUDA配置。
- torch的pip元数据列出nvidia-cublas等依赖，只说明环境中已有CUDA运行库，
  不等于助手此次安装过系统NVIDIA驱动；本聊天未执行服务器torch重装。

图片里关于依赖安装应由用户控制的要求，将作为后续约束：今后服务器缺包时先报告
包名与用途，由用户安装或另行明确授权；不自行处理系统驱动与共享组件。

## 边界

本次没有改动任何系统配置；只把核查报告和筛选后的证据存入本项目日志目录。
不声称已排查其他聊天、账号全部shell历史或所有系统活动。
此前对具体触发原因仅作“常见于升级后未重启”的推测，本次找到自动更新事务记录后才有直接证据。
