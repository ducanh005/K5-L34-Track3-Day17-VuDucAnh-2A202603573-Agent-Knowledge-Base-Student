# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Vũ Đức Anh · **MSSV:** `2A202603573` · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.5-flash-lite` (đơn giá tham chiếu Paid Tier: `$0.30` input / `$2.50` output per 1M tokens)

## 0. Đọc repo (mục 0.1)

1. **Công bằng benchmark & cộng dồn token đa luồng ([`kb/llm.py`](kb/llm.py)):** Mọi hệ thống đều gọi chung `chat()` và `flat_rag.generate()` với cùng model `MODEL_STRONG`, `ANSWER_SYSTEM` và `max_tokens`, chỉ khác phần `context` đầu vào; cache hit vẫn cộng `in`, `out`, `sec` gốc vào `Usage`. Mỗi thread giữ `Usage` riêng qua `threading.local()`; hàm `imap()` gọi `reset_usage()` đầu/cuối mỗi worker rồi dùng `_merge(parent, child)` dưới `_lock` để cộng dồn về thread cha.
2. **Metadata trang ([`kb/crawl.py`](kb/crawl.py)):** Front-matter gồm 7 trường `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (khi nạp lại bằng `read_page()` có thêm `slug` và `markdown`). `links` và `next` dùng trong `agentic_rag.tool_follow_links()` (Part 3) và tạo cạnh `LINKS_TO`/`NEXT` ở Part 5; `symbols` tạo node `Symbol`/`Object` và cạnh `MENTIONS`/`MEMBER_OF` ở Part 5.
3. **Các loại câu hỏi ([`data/questions.json`](data/questions.json)):** 25 câu thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: `flat` RAG dễ thua ở `multi_hop`, `cross_component`, `conflict` (thông tin rải nhiều trang hoặc mâu thuẫn như `q11`) và `aggregation` (cần bao quát toàn trang như `q07`).

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang | Section | Số trang |
|---|---:|---|---:|---|---:|
| `timeline-js` | 24 | `installing` | 10 | `about` | 5 |
| `timeline-react` | 21 | `basics` | 8 | `graph-nexus` | 3 |
| `examples` | 13 | `best-practices` | 7 | `site` | 1 |
| `features` | 12 | `integrations` | 6 | **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (`41.246` ký tự) / `examples-teammessages` (`105` ký tự).
- **Cặp gần trùng khác section (Jaccard 5-word shingle ≥ 0,5):** **16 cặp** (`timeline-js-*` ↔ `timeline-react-*`, cao nhất `0,978` ở `handling-time`).
- **Top symbol (theo số trang xuất hiện):** `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), kế đến `Chart.merge`, `Chart.setProperties`, `Chart.options`, `Chart.expand`, `Graph.neighbours` (cùng 6).
- **Nhận xét:** Chunk-level retrieval gặp ba trở ngại: (1) 16 cặp trang JS/React trùng nội dung làm các trang gần giống nhau chiếm chỗ top-k, (2) biên độ độ dài quá lớn (105–41.246 ký tự) khiến trang API dài dễ bị cắt cụt ngữ cảnh, và (3) ràng buộc tương thích hay mâu thuẫn nằm rải trên nhiều trang khác section (`pdf-export` vs `security`/`third-party-libraries`).

## 2. Chunking, BM25, flat RAG

Trên 23 câu có gold page, `heading_chunks` (808 chunk, trung vị 386 ký tự) đạt mean gold-page recall **93,5%** (đủ 100% gold ở 20/23 câu) so với `fixed_chunks` (499 chunk, trung vị 1.200 ký tự) đạt **92,0%** (19/23 câu):

| Câu hỏi | Gold page | `fixed` top-6 có đủ gold? | `heading` top-6 có đủ gold? |
|---|---|---|---|
| `q01` (WebGL support) | `graph-nexus-integrations-webgl` | Có (1,00) | Có (1,00) |
| `q04` (combo arrangement) | `basics-combos`, `basics-layout-basics` | Có (1,00) | Có (1,00) |
| `q06` (self links + PageRank) | `features-self-links`, `features-graph-centrality` | Có (1,00) | Có (1,00) |
| `q09` (combos in map mode) | `basics-map-mode`, `basics-combos` | Một nửa (0,50) | Một nửa (0,50) |
| `q11` (PDF dependency conflict) | `pdf-export`, `security`, `third-party-libraries` | **Thiếu `pdf-export` (0,67)** | **Đủ cả 3 (1,00)** |
| `q18` (deprecation notice) | `about-deprecation-process`, `installing-upgrading` | Một nửa (0,50) | Một nửa (0,50) |
| `q23` (combos performance) | `about-performance`, `combos`, `layout-basics` | Có (1,00) | Có (1,00) |

**Vai trò breadcrumb và tokenizer:** Breadcrumb (`Title > H2 > H3`) gắn lại tiêu đề trang và ngữ cảnh mục cho từng đoạn ngắn (ví dụ `PDF Export > Dependencies`), giúp BM25 trên `q11` kéo được `graph-nexus-features-pdf-export` vào top-6 mà `fixed` bỏ sót. Tokenizer tách tên chấm và `camelCase` (`GraphNexus.webGLSupport()` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp truy vấn ngôn ngữ tự nhiên khớp chính xác với tên hàm/option trong tài liệu API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer()` (`sufficient=True`) | Đủ bằng chứng ngay sau tìm kiếm ban đầu |
| `q07` (truy xuất nhiều bước) | 3 | `search("centrality directed undirected")` → `open_page("graph-nexus-features-graph-centrality")` → `answer()` | Đủ ngữ cảnh sau khi mở toàn trang (`score=1.0`, vượt `flat` `0.0`) |
| `q24` (unanswerable) | 4 | 4× `search(...)` (`license cost pricing commercial` → `pricing`) | Hết `max_steps=4` (`sufficient=False`), từ chối trả lời |
| `q25` (unanswerable) | 2 | `search("Svelte installation")` → `search("Svelte")` | Hành động không thêm chunk mới (bị kẹt, `sufficient=False`), từ chối trả lời |

*(Ghi chú: trong 25 câu, `judge` không chọn `follow_links` lần nào vì 22/25 câu dừng ở bước 1 và `q07` đi thẳng bằng `search` + `open_page`.)*  
**Chi phí so với `flat`:** `agentic` tốn **56 lời gọi LLM** (`2,2` calls/câu) và **52.313 token vào / 2.589 token ra** (`$0.0009/q`), so với `flat` tốn **25 lời gọi** (`1,0`/câu) và **26.277 vào / 1.650 ra** (`$0.0005/q`) — tức gấp **2,24× số lời gọi** và **1,85× chi phí** để đổi lấy +2 điểm % accuracy (`96%` vs `94%`).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được** trong `data/wiki/_lint.md` (trích nguyên văn từ mục `export`):
  > `- **export**: CONFLICT: PDF export needs no external dependencies as the PDF writer is built into Graph Nexus [graph-nexus-features-pdf-export] vs Nexus PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries].`
  *(Và mục `dependencies-security` ghi thêm trích dẫn từ `[graph-nexus-about-security]`.)*
- **Kiểm chứng trên trang gốc:** Chính xác — [`graph-nexus-features-pdf-export.md`](data/raw/graph-nexus-features-pdf-export.md#L18-L20) viết *"None. The PDF writer is built into Nexus..."*, trái ngược với [`graph-nexus-about-security.md`](data/raw/graph-nexus-about-security.md#L27) (*"requires importing PDFKit and optionally SVG-to-PDFKit"*) và [`graph-nexus-integrations-third-party-libraries.md`](data/raw/graph-nexus-integrations-third-party-libraries.md#L25).
- **Chi phí index wiki ([`out/index_costs.json`](out/index_costs.json)):** **132** lời gọi (`110` page notes + `22` topic compile), **183.891** token vào / **44.082** token ra (`806,3s` LLM time), tổng chi phí **`$0.1654`** (phát hiện 16 cặp trùng, 22 dòng `CONFLICT:`).

## 5. Knowledge graph

Tổng cộng **649 node** và **2.381 cạnh** (chi phí build lớp LLM: **110** lời gọi, **124.365** token vào / **26.564** ra, `211,9s`, **`$0.1037`**):

| Loại node | Số lượng | Quan hệ (`deterministic`: 1.242) | SL | Quan hệ (`llm`: 338) | SL | Quan hệ (`derived`: 801) | SL |
|---|---:|---|---:|---|---:|---|---:|
| `Symbol` / `Page` | 266 / 110 | `MENTIONS` | 434 | `CONFIGURED_BY` | 132 | `MENTIONED_IN` | 475 |
| `Option` / `Feature` | 86 / 54 | `LINKS_TO` | 347 | `PART_OF` | 83 | `RELATED` | 326 |
| `Value` / `Method` | 28 / 28 | `MEMBER_OF` | 256 | `REQUIRES` | 68 | | |
| `Library` / `Component` | 23 / 18 | `IN_SECTION` | 110 | `DEFAULT_IS` | 35 | | |
| `Section` / `Object` / `Event` / `Mode` | 11 / 11 / 10 / 4 | `NEXT` | 95 | `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `IGNORES` / `REPLACED_BY` | 8 / 5 / 4 / 3 | | |

- **Tỉ lệ triple bị loại:** Trong 339 triple thô từ 110 trang, bị loại **0,3%** (1/339) do sai ontology (`site` dùng key `"alternative_to"` thay vì `"relation": "ALTERNATIVE_TO"`), **0,0%** (0/339) do sai evidence (1 triple thiếu `tail_type` được chuẩn hoá thành `Feature`), giữ lại **338** triple.
- **3 triple hữu ích nhất:**
  1. `Map mode -[INCOMPATIBLE_WITH]-> 3D View` `[graph-nexus-features-3d-view]` (`"Map mode is always 2D: \`view3d\` is ignored while a map is shown."`) — giải quyết trực tiếp `q10`.
  2. `chart.serialize -[IGNORES]-> Aggregate Links` `[graph-nexus-features-aggregate-links]` (`"When saving your chart using chart.serialize, link aggregation is ignored."`) — giải quyết `q16`.
  3. `PDF chart export -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]` (`"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit..."`) — nối trực tiếp tới mâu thuẫn `q11`.
- **1 triple sai lọt qua bộ lọc:** `(Graph Nexus:Library) -[REQUIRES]-> (PDF chart export:Feature)` `[graph-nexus-about-security]` — bị đảo vai trò từ câu *"Using PDF chart export requires importing PDFKit..."*. Nó lọt lưới vì cả hai kiểu thực thể đều thuộc `ENTITY_TYPES`, `REQUIRES` thuộc `RELATIONS`, và `evidence_ok()` chỉ kiểm tra câu trích dẫn có xuất hiện trên trang chứ không kiểm tra chiều ngữ nghĩa.

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):** Subgraph gồm 158 node, 374 cạnh, chạm 59 trang (đủ cả 3 trang gold). Sáu trang được chọn gắn đoạn văn vào prompt là `graph-nexus`, `graph-nexus-integrations-angular-reference`, `graph-nexus-about-security`, `graph-nexus-features-pdf-export`, `examples`, `graph-nexus-installing-upgrading` (so với `flat` top-6: `third-party-libraries`, `about-security`, `architecture`, `graph-nexus`, `pdf-export`). `graph` bỏ sót `third-party-libraries` trong top-6 đoạn văn nên đạt recall `0,67` (tuy vẫn có `pdf-export` và `about-security`, nhưng LLM trả lời nghiêng một phía PDFKit, chỉ đạt `0,5` điểm ở cả `graph` và `hybrid`).
- **Thử nghiệm bỏ hub cut-off (`HUB_DEGREE=40` → vô hạn):** Trên `q11`, subgraph phình từ **158 node / 374 cạnh (59 trang)** lên **234 node / 593 cạnh (90/110 trang = 82% corpus)**; trên `q10`, phình từ **261 node / 689 cạnh** lên **498 node / 1.296 cạnh (77% số node toàn đồ thị)**. Trên `q11`, ngữ cảnh cuối cùng (`10.047` ký tự) không đổi nhờ `_edge_score` lọc top-40 cạnh, nhưng chi phí duyệt đồ thị và nguy cơ tràn nhiễu từ các hub (`api-signatures` bậc 176, `combos` bậc 101) tăng mạnh.

## 7. Benchmark

Dữ liệu từ [`out/benchmark.md`](out/benchmark.md) (`25` câu, generator & judge cùng `gemini-3.5-flash-lite`, đơn giá `$0.30 / $2.50` per 1M token, `errors = 0` trên mọi hệ thống):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---:|---:|---:|---:|---|---:|---:|
| `closed_book` | 28% | 0% | 0.99 | 1.0 | 41 / 75 | 0.0002 | 0 |
| `flat` | 94% | 93% | 0.95 | 1.0 | 1051 / 66 | 0.0005 | 0 |
| `agentic` | **96%** | 92% | 2.01 | 2.2 | 2093 / 104 | 0.0009 | 0 |
| `wiki` | 70% | 96% | 0.95 | 1.0 | 2120 / 45 | 0.0007 | 0 |
| `graph` | 72% | 78% | 1.43 | 1.0 | 2560 / 42 | 0.0009 | 0 |
| `hybrid` | 90% | **98%** | 1.24 | 1.0 | 2793 / 58 | 0.0010 | 0 |

| Loại câu | `closed_book` | `flat` | `agentic` | `wiki` | `graph` | `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `aggregation` (n=2) | 25% | 50% | **100%** | **100%** | 50% | 75% |
| `conflict` (n=1) | 0% | 50% | 50% | **100%** | 50% | 50% |
| `cross_component` (n=3) | 0% | **100%** | **100%** | 33% | 67% | **100%** |
| `multi_hop` (n=4) | 38% | **100%** | **100%** | 75% | 25% | 75% |
| `single_hop` (n=13) | 31% | **100%** | 96% | 65% | 88% | 96% |
| `unanswerable` (n=2) | 50% | **100%** | **100%** | **100%** | **100%** | **100%** |

1. **Hệ thống thắng theo loại câu:** `flat` và `agentic` dẫn đầu hầu hết nhóm (`flat` đạt 100% ở `single_hop`, `multi_hop`, `cross_component`, `unanswerable`; `agentic` thắng thêm `aggregation` như `q07` nhờ vòng lặp `search` → `open_page`). `wiki` là hệ thống **duy nhất đạt 100% ở `conflict` (`q11`)** vì bước compile đặt các phát biểu đối lập cạnh nhau thành dòng `CONFLICT:`, nhưng lại thua nặng ở `single_hop` (`65%`) do nén mất chi tiết nhỏ (`q04`, `q15`, `q19`, `q22`). `graph` yếu ở `multi_hop` (`25%` — thua `q17`, `q18`, `q23`) vì mỗi trang chỉ gắn 1 chunk tốt nhất nên dễ hụt đoạn văn nằm ở mục khác; trên nhóm `multi_hop + cross_component + conflict` (`n=8`), `flat` đạt `93,8%`, `hybrid` `81,2%`, `graph` `43,8%` (không đạt điều kiện bonus +15 điểm %).
2. **Recall có giải thích được accuracy không?** Không hoàn toàn: hai trường hợp tiêu biểu đạt `recall = 1,0` nhưng `score = 0,0` là **`flat` ở `q07`** (lấy được `graph-nexus-features-graph-centrality` nhưng chunking theo H2 đẩy `Betweenness` ra khỏi top-6) và **`hybrid` ở `q17`** (lấy được `aggregate-links` nhưng chỉ chọn chunk `Enabling`, bỏ qua chunk `Introduction` chứa trạng thái `beta`). Ngược lại, ở `q09` và `q18`, `flat` chỉ đạt `recall = 0,5` nhưng vẫn ghi `1,0` vì 1 trang đã chứa đủ thông tin cần thiết.
3. **Điểm hoà vốn & khoảng tin cậy bootstrap 95%:** Với cấu hình hiện tại, chi phí mỗi câu của `wiki` (`$0,000748/q`) và `graph` (`$0,000874/q`) đều **cao hơn** `flat` (`$0,000480/q`) do context đầu vào dài gấp 2,0–2,4× (`2.120` và `2.560` token so với `1.051` token của `flat`). Do đó chi phí index (`$0,1654` cho `wiki`, `$0,1037` cho `graph`) **không bao giờ được bù** bằng tiết kiệm token lúc hỏi; giá trị của chúng chỉ đến khi cần phát hiện mâu thuẫn (`wiki` ở `q11`). Với 25 câu, bootstrap 1.000 lần có hoàn lại cho hiệu accuracy so với `flat`: `agentic - flat = +2,0%` (`CI 95%: [-6,0%, +12,0%]`, chứa 0), `hybrid - flat = -4,0%` (`[-14,0%, +4,0%]`, chứa 0), `graph - flat = -22,0%` (`[-38,0%, -8,0%]`), `wiki - flat = -24,0%` (`[-48,0%, -4,0%]`). Tức là trên 25 câu, chênh lệch ~15–20+ điểm % mới tách biệt có ý nghĩa khỏi `0`.
4. **Kiểm tra tay judge (5 câu):** Đồng ý **4/5 (80%)** (`flat/q07=0.0`, `flat/q11=0.5`, `wiki/q11=1.0`, `agentic/q13=0.5`). Lệch 1 câu ở **`wiki/q07`**: judge chấm `1,0`, nhưng người chấm khắt khe sẽ hạ còn `0,5` vì câu trả lời tự gán nhầm nhãn "conflict" cho quan hệ kế thừa giữa PageRank và eigencentrality. Khi judge dùng cùng model `gemini-3.5-flash-lite` với generator, dễ xuất hiện thiên lệch tự ưu ái văn phong/cách trích dẫn quen thuộc và ưu tiên câu trả lời dài, liệt kê rõ ràng (Zheng et al. 2023; Panickssery et al. 2024).
5. **Giới hạn:** Tập thử nhỏ (25 câu; `conflict` n=1, `aggregation` n=2), chạy 1 lần, judge cùng họ/model với generator, và chi phí tính theo giá niêm yết Paid Tier tham chiếu (`$0,30/$2,50`).

### Bonus — Global Summaries (Louvain)

Thực hiện trên [`kb/global_rag.py`](kb/global_rag.py) bằng `nx.community.louvain_communities(seed=42)` trên đồ thị vô hướng bỏ các cạnh cấu trúc (`IN_SECTION`, `NEXT`, `MEMBER_OF`), thu được **15 cộng đồng** (8–165 node). Tóm tắt 15 cộng đồng tốn `15` lời gọi fast (`31.805` vào / `6.017` ra, `27,4s`, `$0.0246`, lưu tại `out/community_summaries.json`). Khi đo map-reduce trên 2 câu `aggregation` (`q07`, `q21`), kết quả đạt **`0%` (0.0 / 0.0)** với `16` calls/câu (`$0.0032/q`): nguyên nhân là `q07` (tham số `directed:true` của Betweenness) và `q21` (liệt kê 17 ngôn ngữ không được WebGL hỗ trợ) là truy vấn liệt kê chi tiết trong từng trang đơn lẻ, bị nén mất khi tóm tắt cộng đồng — khác với câu hỏi tổng hợp chủ đề toàn corpus (như *"các nhóm rủi ro chính của SDK là gì"*) mà Microsoft GraphRAG Global Search nhắm tới.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn `flat` RAG với `heading_chunks` và tokenizer tách `camelCase` làm mặc định, kết hợp nâng cấp có chọn lọc lên `agentic` cho truy vấn nhiều phần và chạy `compile_wiki` (`_lint.md`) định kỳ để bắt mâu thuẫn tài liệu, vì số liệu mục 7 cho thấy `flat` đạt tới `94%` accuracy với độ trễ thấp nhất (`0,95s`) và chi phí rẻ nhất (`$0,0005/q`), trong khi `agentic` đẩy accuracy lên `96%` (100% ở `aggregation` và `multi_hop`) mà không cần chi phí bảo trì knowledge graph (`$0,1037` build, chỉ đạt `72%` khi chạy độc lập), còn `wiki` phát huy giá trị cao nhất ở bước kiểm toán mâu thuẫn (`100%` trên `q11`) thay vì thay thế hoàn toàn tìm kiếm cấp đoạn."*
