# 给 PKM/内容定址风格大表的铺路笔记

> 面向 lunar02 这类"小计算组 + 大稀疏查表"项目。Qwen4 Engram 的 SSD 驻留方案能直接搬多少、哪堵墙搬不动，都记在这里。

## 两种定址方式，一堵承重墙

| | 哈希定址（Qwen4 Engram / lunar02 `NGramMemory`） | 内容定址（PKM / lunar02 主线） |
|---|---|---|
| 地址来源 | 最近 K 个 token id 的滚动哈希取模 | hidden state 经线性层算查询向量，两阶段 top-k |
| 地址何时已知 | **上一个 token 采样完成时** | **forward 进行到该层时** |
| SSD 可预取性 | 天然可预取，可与上一步计算完全重叠 | 不可预取，读取在关键路径上 |
| 每 token 读取量 | 16 行 ≈ 1.3KB（4bit） | top-8 行 × d_v（可同量级） |

lunar02 的 brief 里写得很清楚："可微定址的地址在 forward 中途才确定，SSD 读取无法预取——这是存储层设计的承重墙"。Qwen4 Engram 的存在等于工业界替哈希支线投了一票：**哈希定址 + SSD 懒加载已经是 shipped 的生产方案**，llama.cpp 为它专门做了 `TENSOR_READ_LAZY`。

## 从本次部署实测提炼的数字（M5 Pro NVMe）

- Engram 表 10.7GiB mmap 驻留 SSD，服务稳态物理内存 7.3GB，decode 54-58 tok/s 不降速
- 每 token 16 次行读取 ≈ 1.3KB，即使 100 tok/s 也才 ~5MB/s、1600 IOPS——苹果 NVMe 的 4K 随机读（QD1 约 50-100µs）在这个负载下毫无压力
- 冷页逐出由内核 mmap 语义免费获得，不需要自己写换页逻辑；要优化的是**热行缓存**（Zipf 头部行驻内存，避免反复 fault）

## 搬到内容定址表时需要自己解决的三件事

1. **预取替身**：地址不可预知，就用"上一层的地址分布"做投机预取——相邻层/相邻 token 的 top-k 地址有相关性（lunar02 的 routing purity 探针可以直接量化这个相关性，决定投机预取的命中率上限）。
2. **行格式**：4KB 对齐行 + memmap（`disk_table.py` 已经是这个形态）；三值化值表（~1.58bit/参数）把行宽压到 100B 级后，一次 4KB 读能带 40 行，局部性白赚。
3. **热缓存策略**：Zipf 前 ~1% 行驻 RAM 的 LRU（`disk_table.py` 的 cache=200_000 就是雏形）；哈希表因为地址均匀反而缓存收益低，内容定址的访问分布更偏，热缓存收益更大——这是内容定址路线被低估的优势。

## 可复用的工程件

- `bin/mlx`：注册表第 5 字段分流后端，将来 PKM 推理引擎可以作为第三个后端接进来，客户端零改动
- 内存账本方法（`docs/memory-math.md`）：footprint / mapped file / swap 三件套区分"真占用"和"缓存假象"，PKM 引擎做预算时直接套用
- llama.cpp 的 `TENSOR_READ_LAZY` 实现（`src/models/qwen4exp.cpp`）：按行懒加载张量的最小参考实现

## 一句话

哈希支线（Engram 同构）：今天就能用，本仓库即是。内容定址主线（PKM）：墙还在，但墙的高度现在可以量化——读取量小（KB/token 级）+ 热缓存偏斜 + 投机预取，三件事都有现成的探针可以测上限。
