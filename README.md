# qwen4-ssd-mac

把 Qwen4-35B-A3B（35B MoE + 20B n-gram 表 + MTP）塞进 48GB 的 Mac，**真实内存只占 7.3GB**，decode 54+ tok/s，上下文 512K。

核心思路：Qwen4 的 Engram n-gram 表（20B 参数、10.7GiB）是**哈希定址**的稀疏嵌入——每个 token 只读 16 行 ≈ 1.3KB，且地址在上一个 token 采样完成时即可预知。这意味着它根本不需要驻留内存：llama.cpp 对该表使用 `TENSOR_READ_LAZY`，mmap 按需分页，冷页在内存压力下自动逐出。**"换更小的量化"和"把表装到 SSD"在这里是同一个动作。**

> English TL;DR: Run Qwen4-35B-A3B on a 48GB Apple Silicon Mac with only ~7.3GB wired memory and 54+ tok/s decode. The trick: Qwen4's 20B-param n-gram embedding (Engram) is hash-addressed, so llama.cpp lazy-loads it straight from the mmap'd GGUF on SSD instead of pinning it in RAM. This repo packages the deployment recipe, a unified `mlx` server-manager script, memory math, and design notes for content-addressed (PKM-style) memory tables.

## 实测（M5 Pro / 48GB / macOS 27）

| 配置 | decode | 物理内存 | 上下文 |
|---|---|---|---|
| mlx-lm 4bit（全量驻留） | 21 tok/s | 32.6 GB | ~128K |
| llama.cpp v1.1.1 + IQ4_XS + KV q8 | 29–35 tok/s | 7.5 GB | 512K |
| **llama.cpp master + IQ4_XS + KV q8（本仓库默认）** | **58 tok/s（xhigh 长生成 54）** | **7.3 GB** | **512K** |
| + MTP draft（b13005+ 修复后实测） | 46–56 tok/s（倒贴） | — | — |

MTP 投机解码在 master 上已能正确工作（接受率 ~50%），但 2B 草稿的开销 ≈ 大模型 40%，平均步长 2.0 时收支相抵。等 DFlash2（块扩散草稿，PR #33695）合并后再开，draft 文件才 1.87GB，留着不亏。

## 快速开始

```bash
git clone https://github.com/antionair/qwen4-ssd-mac.git
cd qwen4-ssd-mac
scripts/install.sh          # 构建 llama.cpp master + 下载模型 + 注册 + 启动
```

装完后永远只有三条命令：

```bash
mlx start qwen4     # 启动（~30s 就绪，OpenAI 兼容 http://127.0.0.1:8080/v1）
mlx stop qwen4      # 停止，内存全释放
mlx                 # 看状态/列表
```

`install.sh` 做的事（每步可跳过，见 `--help`）：

1. `scripts/build-llama-master.sh`：从源码构建 llama.cpp master（≥ qwen4exp MTP/Metal FA 修复），装到 `~/.local`，含 rpath 修复；**不碰 brew 的版本**
2. 用 `hf` 下载 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 `UD-IQ4_XS`（29.8GiB，n-gram 表是独立的 10.7GiB 分片）+ 可选 MTP draft（1.87GiB）
3. 安装 `bin/mlx` 到 `~/.local/bin`，初始化 `~/.mlxenv/`，按你的 `$HOME` 生成注册表
4. 启动并做一次真实生成验证

客户端接入：`base_url = http://127.0.0.1:8080/v1`，模型名默认 alias 成一个固定字符串（见注册表），API key 随便填。

## 档位（reasoning effort）

Qwen4 模板只收 `off / low / high / xhigh`。本仓库的默认档是 **xhigh**（本地不在乎 token）；`patches/qwen4_chat_template.jinja` 通过 `--chat-template-file` 挂载，额外把 `medium` 映射为 `high`——任何客户端发任何档位都不会 400/500。

## 内存为什么会"看起来很高"

Activity Monitor 会把 mmap 文件页算进进程内存（~20GB+），但那是**可随时逐出的磁盘缓存**，不是真实占用。真实占用 = physical footprint（`vmmap -summary <pid>`），512K 上下文 q8 KV 下约 7.3GB。判断有没有真的紧张：看 `sysctl vm.swapusage` 是否持续增长。账本细节见 [docs/memory-math.md](docs/memory-math.md)。

## 仓库结构

```
bin/mlx                          统一模型服务管理（mlx-lm / llama.cpp 双后端，注册表驱动）
scripts/install.sh               一键部署
scripts/build-llama-master.sh    从源码构建 llama.cpp master（含 rpath 修复）
patches/qwen4_chat_template.jinja  思考档位补丁（medium→high）
docs/memory-math.md              48GB 内存预算全账本（KV 公式、量化选择、wired limit）
docs/pkm-style-tables.md         给 PKM/内容定址风格大表（lunar02 类项目）的铺路笔记
extras/                          可选件（launchd 开机自启模板等）
```

## 为什么是 GGUF/llama.cpp 而不是 MLX

- mlx-lm 的 qwen4_exp 移植（2026-12 时）是全量驻留：32.6GB 钉死，无 SSD offload，无 MTP，21 tok/s
- llama.cpp 对 Engram 表做了 `TENSOR_READ_LAZY`（为 SSD 而生），master 的 Metal FA 修复让 decode 翻倍
- MLX 版仍保留为注册表里的 `qwen4mlx` 条目作回退，`mlx` 脚本按注册表第 5 字段自动分流后端

## 许可

Apache-2.0（`patches/qwen4_chat_template.jinja` 衍生自 Qwen 模型的聊天模板，同为 Apache-2.0）。模型权重遵循 Qwen 的 Apache-2.0；量化文件来自 unsloth。
