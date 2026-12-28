# Retrieval and serving tables

[OpenRec Algorithms](../README.md)

## Recall

Every algorithm implements `recall(user_triggers, item_triggers)`; `item_cf_i2i` and `item_seq_emb` also
implement a `dump_*` method used to write the offline tables.

| Algorithm | Class | Method |
|---|---|---|
| item_cf_i2i | `ItemBasedI2I` | item co-occurrence within a user's sequence, damped by `1/log(len+1)`, normalized by `sqrt(count_i * count_j)` |
| user_cf_u2i | `UserBasedCF` | inverse-popularity weighted user similarity, followed by unseen-item aggregation from the top similar users |
| content | `ContentBasedI2I` | TF-IDF cosine similarity over field-prefixed category, tags and title tokens |
| item_seq_emb | `EventEmbedding` | word2vec (gensim) over per-user item sequences; `dump_vectors` exports 10-dim vectors |
| user_cf_u2u | Spark `user_cf_u2u` | inverse-popularity weighted shared-item similarity between users |
| content_u2u | Spark `content_u2u` | profile-token Jaccard similarity between users |
| user_als_u2u | Spark `user_als_u2u` | Nearest users from ALS latent vectors, published under the `user-als-u2u` serving name |
| hot | `Hot` | click counts normalized by the maximum |
| new | `New` | freshness min-max normalized over the observed `pub_time` range, raised to `power` (31) |

`ItemEntityEmbedding` remains reserved for learned dense content vectors. `ContentBasedI2I` is the
implemented sparse content recall path and requires no model service or external download.

All of them are computed **per scene** — group events by `scene` before constructing them, as
`gen_recall_data.py` does. `item_cf_i2i`, `content_i2i`, and `item_seq_emb` require item triggers;
`user_cf_u2i` requires a user trigger; User U2U algorithms produce candidate-user rows or vectors;
hot and new do not require triggers. Spark recall jobs write Hive/Parquet results and publish their
serving tables through the same versioned release protocol as hot and item-CF.

Two behaviours worth knowing:

- **item_cf_i2i merges across triggers.** An item reachable from several triggers is emitted once, keeping its best score; triggers themselves are never recalled back; the result is truncated to `recall_size`. The similarity matrix is quadratic in sequence length, so it is computed once per instance and reused by `recall()` and `dump_i2i()`.
- **item_seq_emb tolerates unknown triggers.** `min_count=5` keeps rare items out of the word2vec vocabulary, so a trigger may be absent; those are skipped, and a request where none are known returns an empty list rather than raising.

## Scheduled serving-index coverage

| Graph | Serving table | Scheduled algorithm | Serving alias |
|---|---|---|---|
| item | hot / new | hot / new | `openrec-recall-{table}-active` |
| item | item-cf-i2i / content-i2i / user-cf-u2i | item_cf_i2i / content_i2i / user_cf_u2i | `openrec-recall-{table}-active` |
| item | item-seq-emb | item_seq_emb | `{scene}-item-seq-emb-index` |
| item | item-search | text_search (item) | `openrec-recall-item-search-active` |
| item | query-title-emb | query_title_emb | `query-title-emb-index` (global) |
| user | user-cf-u2u / content-u2u / user-als-u2u | user_cf_u2u / content_u2u / user_als_u2u | `openrec-recall-{table}-active` |
| user | user-search | text_search (user) | `openrec-recall-user-search-active` |
