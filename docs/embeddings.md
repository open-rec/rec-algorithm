# Text and vector retrieval

[OpenRec Algorithms](../README.md)

Run the examples from the `rec-algorithm` root after [installing the dependencies](development.md#install) for your workload.

## Query embedding names

The default item language vectors are `item_title_emb.csv`; the old duplicate
`query_embedding.csv` is removed. User factors remain `user_als_emb.csv`. `query_qwen_emb` identifies Qwen query-to-item recall from the Music CRS
experiment: Qwen3-Embedding-8B, last-token pooling and normalized 4096D vectors. Its encoder
runs upstream; `QueryQwenEmbeddingRecall` consumes matching precomputed vectors.

`algorithm.recall.query_embedding.QueryEmbeddingRecall` remains the generic cosine API
for existing sequence/history callers. A generic vector operation does not identify its
encoder; strategy and artifact names do. No other recall algorithm changes in this rename.

## 文本向量模型配置

`algorithm.recall.text_embedding.TextEmbeddingEncoder` 通过模型名称加载 Qwen3 文本模型，
离线 item 与在线调用方的 query 必须使用同一模型及 revision。
当前默认名称为 `Qwen/Qwen3-Embedding-0.6B`，可以通过环境变量或生成器 `--model` 覆盖。
此编码器使用 Qwen3 的 query instruction、last-token pooling 和 L2 归一化；
更换其他模型家族时需要对应的编码实现，不能仅替换名称沿用 Qwen3 的预处理。

| 环境变量 | 用途 | 默认值 |
| --- | --- | --- |
| `OPENREC_TEXT_EMBEDDING_MODEL` | 模型名称 | `Qwen/Qwen3-Embedding-0.6B` |
| `OPENREC_TEXT_EMBEDDING_REVISION` | 远端提交号或本地模型文件指纹 | `main` |
| `OPENREC_MODEL_CACHE` | 模型缓存目录 | 模型库默认缓存位置 |
| `OPENREC_TEXT_EMBEDDING_DEVICE` | 推理设备 | `cpu` |
| `OPENREC_TEXT_EMBEDDING_MAX_LENGTH` | 最大 token 数 | `512` |
| `OPENREC_TEXT_EMBEDDING_INSTRUCTION` | query 检索任务说明 | `Given a search query, retrieve relevant items that match the query` |

安装 `.[text]` 后执行（也可在本地 rec-algorithm 镜像的训练 Python 环境中运行）：

```bash
python -m tool.gen_text_embedding_data --item ../openrec/data/test/item.csv --output ../openrec/model/recall/item
```

默认仅生成 `item_title_emb.csv`（title）。显式增加 `--include-content` 可生成
可选的 `item_content_emb.csv`（title/category/tags），该文件不随默认产物发布。
生成器返回模型名称、实际 revision、维度、预处理和数据校验值，CLI 将其输出到日志，
不再单独生成 Qwen 专属 manifest。
不记录机器上的绝对路径。模型缓存可挂载至容器任意目录，并通过 `OPENREC_MODEL_CACHE` 指定。
已有 ModelScope 模型按 `<cache>/<namespace>/<model>` 解析并离线加载，
例如模型名称 `Qwen/Qwen3-Embedding-0.6B`；本地模型通过权重和 tokenizer 等文件的 SHA-256
生成 revision 指纹，查询侧可使用生成日志中的 revision 验证是否加载了相同文件。

查询侧复用 `TextEmbeddingEncoder().encode_query(text)`，得到的向量用于检索这两张语言向量表。
发布时应保留生成日志中的 model_name/revision/max_length 和 query instruction 配置；更换模型或预处理需重新生成两张表。
该 Python 入口尚未接入 rec-server 的 HTTP 请求流程。

离线全文检索数据统一输出为 `recall/item/text_search.csv` 和
`recall/user/text_search.csv`。离线算法名为 `text_search`，线上通道名为 `item_search` / `user_search`；item/user 分别发布到 `item-search` / `user-search`，
user 任务设置 `target_type=user`，输出路径独立为 `user_text_search`。

## Scheduled title embeddings

`query_title_emb` reads the latest non-deleted item snapshot as of the business date,
ignores scene, skips blank titles, and rejects duplicate global item IDs. It sends raw
titles (no query instruction) to the configured vLLM `/v1/embeddings` endpoint, validates
model, dimensions, indexes and finite nonzero vectors, then L2-normalizes the results.
The output schema is `item,vector,dt`, saved under the `query_title_emb` HDFS output path.
Spark caches generated vectors on executor disk during output and publication, avoiding
repeated inference for each action. Long titles exceeding the server token limit fail
the job; no partial candidate corpus is activated.

The runner accepts `algorithm=query_title_emb`. Configure `EMBEDDING_ENDPOINT`,
`EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, and optional `EMBEDDING_API_KEY` consistently
with rec-server and rec-console. Offline batching uses `EMBEDDING_BATCH_SIZE=32`,
`EMBEDDING_PARTITIONS=1`, and `EMBEDDING_BATCH_TIMEOUT_SECONDS=60` by default, independently
of the online request timeout. Model paths and GPU loading remain owned by vLLM.

rec-console prepares `openrec-recall-query-title-emb-YYYYMMDD-rNNN`, validates the staged
count, blocks writes, and atomically activates the global alias. It retains at least two
releases for rollback. The existing per-scene sequence-vector publisher remains separate.

## CPU bootstrap and optional title vectors

`tool.build_default_artifacts` and `tool.gen_recall_data` now default to CPU recall
and rank artifacts without loading a language model. They do not require transformers
or download Qwen weights. The bundle checker accepts both CPU-only bundles and bundles
with `recall/item/item_title_emb.csv`; every included output is checksummed.
A rebuild preserves existing title vectors when the item CSV and vector checksum match
the previous manifest, even if events or rank feature definitions changed.

To generate a complete language-enabled bundle, install `rec-algorithm[text]`, configure
the model cache as described above, then run:

```shell
python -m tool.build_default_artifacts --data ../openrec/data/test \
  --model-root ../openrec/model --include-text-embeddings
```

The same flag is available on `tool.gen_recall_data`. Ordinary standalone/cluster
bootstrap does not enable it; enabling online query embedding requires a matching
precomputed title table and inference service. No substitute vectors are generated.
