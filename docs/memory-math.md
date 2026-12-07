# 48GB Mac 跑 Qwen4-35B-A3B 的内存全账本

## 硬约束：GPU 工作集上限

Apple Silicon 上 Metal 能钉住的内存有上限，48GB 机器实测：

```python
import mlx.core as mx
mx.metal.device_info()["max_recommended_working_set_size"]
# 40200896512 ≈ 37.4 GiB
```

任何"全量驻留 GPU"的方案，权重 + KV + 激活都必须塞进 37.4 GiB。这就是 mlx-lm 路线（32.6GB 权重全钉）只剩 ~4.8GiB 给 KV 的原因。

## Qwen4-35B-A3B 的存储构成（GGUF UD-IQ4_XS）

| 部分 | 大小 | 驻留方式 |
|---|---|---|
| 主干（35B MoE，3B 激活，IQ4_XS） | 19.1 GiB | mmap，热页渐驻 |
| Engram n-gram 表（20B 参数） | 10.7 GiB（独立分片） | **TENSOR_READ_LAZY，纯按需** |
| MTP draft（可选，Q8_0） | 1.87 GiB | 不加载则为 0 |

Engram 表每 token 只读 16 行（bigram/trigram × 8 heads）× 128 维 ≈ **1.3KB**，且行号由最近 token 的滚动哈希决定——**上一个 token 采样完，下一步要读哪些行就已知**，可预取。这是它能放 SSD 的理论基础（对比：内容定址的 PKM 表地址要 forward 中途才算出，无法预取，见 pkm-style-tables.md）。

## KV 缓存公式（决定上下文能开多大）

每层全注意力（共 10 层，其余 30 层是 Gated DeltaNet，状态定长不占 KV）：

```
bytes/token = 层数 × KV头数 × head_dim × 2(K和V) × 每元素字节
bf16:  10 × 2 × 256 × 2 × 2B = 20 KB/token
q8_0:  ≈ 10 KB/token（+ QSA indexer K 缓存 ~2.5KB/token）
```

实测（footprint 差值）：512K × q8 ≈ 6.9GB ≈ 13.5KB/token（含 indexer）。

| 上下文 | KV bf16 | KV q8_0 |
|---|---|---|
| 128K | 2.6 GB | 1.7 GB |
| 512K | 10.5 GB | 6.9 GB |
| 1M | 21 GB | 13.8 GB |

llama.cpp 的 KV 是**启动即预分配**（`-c` 多大就占多大），这是最大的固定开销。`-ctk q8_0 -ctv q8_0` 需要 `-fa on`。

## 三种部署形态的真实占用（M5 Pro 48GB 实测）

| 形态 | physical footprint | 说明 |
|---|---|---|
| mlx-lm 4bit 全驻留 | 32.6 GB | 顶到 wired limit，KV 只剩零头，swap 上涨 |
| llama.cpp 1M ctx q8 | 14.4 GB | KV 预分配 13.8GB 是大头 |
| **llama.cpp 512K ctx q8（默认）** | **7.3 GB** | 甜区 |

## Activity Monitor 假象

llama-server 的 RSS 会显示 ~30GB：其中 ~20GB 是 mmap 文件页（模型文件本身的缓存），内存压力时内核自动逐出，**不是真实占用，也不会导致 swap**。看真实占用：

```bash
vmmap -summary $(pgrep -f "llama-server -m" | head -1) | grep "Physical footprint"
sysctl vm.swapusage   # used 持续上涨才是真紧张
```

注意 macOS 不会主动清空已换出的 swap——部署从全驻留方案切换过来后，旧的 swap 占用会留一段时间，重启即清。

## 调参旋钮（都在注册表一行里）

- `-c N`：上下文，KV 预分配随之线性变
- `-ctk/-ctv q8_0|q4_0`：KV 量化，再省一半（V 用 q4 有质量风险，K 相对耐操）
- `--spec-draft-n-max`：MTP 步长（当前版本不赚，见 README）
- 量化档：UD-IQ4_XS 29.8GiB ↔ UD-Q4_K_XL 33.8GiB（质量更好，n-gram 分片不变）
