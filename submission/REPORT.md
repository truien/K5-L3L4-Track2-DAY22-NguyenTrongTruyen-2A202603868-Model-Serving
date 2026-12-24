# LAB 22 · Đo phục vụ mô hình cho Trợ lý Vận hành

Nguyễn Trọng Truyền · 2A202603868 · Ngày đo 08/12/2026 (UTC+7)

Máy đo chạy Ubuntu 26.04.1 x86_64, dùng AMD Ryzen 7 H 260, khoảng 30 GiB RAM khả dụng cho hệ điều hành và iGPU Radeon 780M. Engine llama.cpp b12977 (commit `1579b0254`) với backend Vulkan. Mô hình là Qwen3-0.6B theo chế độ thử nhanh của đề.

## Khuyến nghị

Cho cấu hình thử nghiệm trên máy này, chọn **llama-server b12977 (Vulkan), Qwen3-0.6B-BF16, `-np 4 -c 16384`** và đặt khối system + tool cố định trước giờ và câu hỏi. Ở knee **1,551 request/giây**, TTFT p95 là **1,53 s**, ITL p95 **71 ms** và goodput **1,291 request/giây**. BF16 là bản duy nhất qua hai cửa đã đo, với 22/30 câu tiếng Việt đúng.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-BF16.gguf | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1,551 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL p95 ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với attention GQA của các cấu hình Qwen3 này, số byte KV/token bằng `2 × số lớp × số đầu KV × kích thước đầu × số byte mỗi phần tử`. Hệ số 2 đầu tiên tính cả key và value. f16 dùng 2 byte/phần tử, còn q8_0 dùng 34 byte cho mỗi khối 32 phần tử, tính cả hệ số tỉ lệ của khối.

| Cấu hình | Số lớp | Đầu KV | Kích thước đầu | f16 (byte/token) | f16 tại 4.096 token (MiB) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |

Đối chiếu Qwen3-0.6B-Q4_K_M với `llama-server -c 4096 -np 1 -v`. Server cấp 448,00 MiB cho KV f16 và 238,00 MiB cho KV q8_0, khớp công thức với sai lệch 0,00% ở cả hai. Dung lượng trên chỉ tính bộ đệm KV. Đổi kiểu KV từ f16 sang q8_0 giảm 46,88% dung lượng bộ đệm ở cùng 4.096 ô. Các phép đo tải dùng KV f16.

## 2 · Thứ tự prompt

Dự đoán trước khi đo. A có TTFT trung vị thấp nhất vì khối system và tool ở đầu tạo tiền tố chung dài. Hai lượt B phải tính lại gần hết prompt sau khi token giờ thay đổi. Dự đoán `--cache-reuse 256` không khôi phục được phần tiền tố đó, nên hai biến thể B sẽ có TTFT tương đương.

Đo trên Qwen3-0.6B-Q4_K_M, `-c 8192 -np 1`, một lượt warm-up rồi 20 lượt tính điểm cho mỗi biến thể, tối đa 8 token đầu ra.

| Bố cục | `--cache-reuse` | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|---:|
| A · khối cố định trước | 0 | 44 | 2990 | 42,5 |
| B · giờ trước | 0 | 1622 | 14 | 3018,5 |
| B · giờ trước | 256 | 1657 | 14 | 3018,5 |

Kết quả khớp dự đoán. Đặt giờ trước làm TTFT trung vị cao gấp khoảng 37 lần. Khi giờ thay đổi, bố cục B chỉ dùng lại 14 token đầu. Trong llama.cpp b12977, cơ chế dịch KV có thể bỏ qua token đã nằm trong cache. Token giờ mới trong prompt vẫn chặn đoạn khớp, nên reuse 256 giữ nguyên số token phải tính lại.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng đã ghi trong `submission/gate.json` trước khi đo là mean KLD ≤ 0,05, trùng token top-1 ≥ 90% và giảm tối đa 5 điểm phần trăm trên 30 bài tiếng Việt so với bản lớn nhất. Mức giảm này cho phép sai thêm tối đa một câu. Hai ngưỡng đầu kiểm tra độ lệch phân phối và mức giữ nguyên lựa chọn top-1 so với BF16.

Mỗi bản chạy `llama-bench` 5 lần cho pp512 và tg128. Bảng ghi trung bình ± độ lệch chuẩn. KLD và tỷ lệ PPL dùng cùng 8 đoạn × 512 token của văn bản LogiX, với logits gốc tính trực tiếp từ bản BF16. Cửa 3 dùng 30 câu LogiX tiếng Việt với giải mã greedy, tối đa 32 token/câu. `gate.json` được lưu lúc 21:19:52, trước khi chạy benchmark.

| Bản | GiB | pp512 (token/s) | tg128 (token/s) | Mean KLD | Trùng top-1 (%) | PPL / PPL BF16 | Đúng / 30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,37 | 3377,3 ± 37,4 | 155,2 ± 1,4 | 0,057368 | 85,784 | 1,039144 | 17 | Trượt cửa 1 và 3 |
| Qwen3-0.6B-Q8_0 | 0,60 | 3166,2 ± 113,3 | 109,0 ± 1,0 | 0,001385 | 97,353 | 0,999409 | 20 | Trượt cửa 3 |
| Qwen3-0.6B-BF16 | 1,12 | 1696,6 ± 30,0 | 63,8 ± 0,2 | 0,000000 | 100,000 | 0,999999 | 22 | Qua hai cửa đã đo |

Trên Radeon 780M với Vulkan, Q4_K_M đạt 2,43 lần tốc độ decode và 1,99 lần tốc độ prefill của BF16 trong `llama-bench`. Q8_0 cũng nhanh hơn BF16 ở cả hai pha, nhưng mất 2 câu đúng, tương đương 6,67 điểm phần trăm, vượt ngưỡng 5 điểm. Q4_K_M mất 5 câu đúng (16,67 điểm phần trăm) và vượt cả hai ngưỡng phân phối. BF16 được chọn để chạy tải, với điểm tuyệt đối 22/30.

![Quant ladder](../results/quant.svg)

### Chạy thử model nhẹ

Đã tải Qwen3-0.6B-BF16 và tạo các bản Q8_0, Q4_K_M bằng `llama-quantize`. Bản nhẹ nhất là `models/Qwen3-0.6B-Q4_K_M.gguf` (397 MB). Chạy riêng từng bản Q4_K_M và BF16 với `llama-server -c 4096 -np 1` rồi gửi một câu tiếng Việt qua `/completion` ở chế độ streaming. Câu `vi01` hỏi biển số xe chở đơn LX13204592. Cả hai bản trả lời «Biển số: 51C-205.66», đúng biển số đáp án.

| Bản | TTFT (ms) | Thời gian toàn request (ms) |
|---|---:|---:|
| Qwen3-0.6B-Q4_K_M | 110 | 217 |
| Qwen3-0.6B-BF16 | 174 | 413 |

Đây là một request trên mỗi bản, với 117 token đầu vào và cache trống. Kết quả gate vẫn dựa trên toàn bộ 30 câu và phép đo KLD trong bảng trên.

## 4 · Knee

SLO đặt trước khi đo là TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Kiểm ITL bằng p95 của ITL trung bình theo từng request tại mức tải được đề xuất. Dự đoán tăng slot có thể giảm thời gian chờ, nhưng sẽ làm nhịp decode của từng request chậm dần.

Chọn bản qua gate có tốc độ decode trung bình cao nhất để chạy sweep trên chính bản đó. Đo với 1, 2 và 4 slot, mỗi mức tải 20 request open-loop với seed 22 và 32 token đầu ra.

Với BF16, script phát request theo cùng một chuỗi khoảng đến Poisson ở mọi mức, co giãn chuỗi theo rate. Mỗi slot có 4.096 token context (`-c 4096 × np`). Hai đợt warm-up đồng thời nạp tiền tố chung vào mọi slot. Đặt `ignore_eos` để giữ chiều dài đầu ra. Danh sách rate được chọn tự động từ một request chạy riêng với `-np 1`. Knee là mức cao nhất trong dãy liên tục từ tải nhẹ mà p95 TTFT đạt SLO, mọi request thành công và tốc độ hoàn tất đủ gần tốc độ đến theo kiểm tra ổn định của starter.

Mỗi ô dưới đây ghi **TTFT p95 (s) / ITL p95 (ms)**. In đậm là knee của cấu hình. Dấu † đánh dấu mức tải starter xác định hàng chờ đang tăng, còn ô trống có dấu — là mức bỏ qua theo điều kiện dừng của sweep.

| Tải đến (req/s) | `-np 1` | `-np 2` | `-np 4` |
|---:|---:|---:|---:|
| 0,620 | 1,39 / 25 | 1,65 / 35 | 0,51 / 49 |
| 0,931 | **1,74 / 25** | 1,63 / 43 | 0,84 / 58 |
| 1,241 | 2,54 / 25 | **1,70 / 42** | 1,01 / 68 |
| 1,551 | 4,16 / 25 | 2,73 / 44 | **1,53 / 71** |
| 1,861 | 5,17 / 25 † | 4,00 / 44 † | 2,55 / 49 |
| 2,482 | — | 6,20 / 44 † | 3,45 / 48 † |
| 3,102 | — | — | 4,09 / 49 † |

Từ 1 lên 2 rồi 4 slot, knee tăng từ 0,931 lên 1,241 rồi 1,551 request/giây. Đổi lại, ở cùng mức tải 0,620 request/giây, ITL p95 tăng từ 25 lên 35 rồi 49 ms. Với 4 slot tại knee, 20/20 request hoàn tất tương ứng 1,359 request/giây. Có 19/20 request đạt cả hai ngưỡng, cho goodput 1,291 request/giây. Ở mức kế tiếp 1,861 request/giây, TTFT p95 tăng lên 2,55 s và vượt SLO.

![Knee](../results/sweep.svg)

## Giới hạn

- Qwen3-0.6B là mô hình nhỏ dùng để thử nhanh. Độ trễ và thứ hạng của các cấu hình slot có thể thay đổi với bản 8B, backend khác hoặc máy khác. Các lượt đo chạy trên iGPU dùng chung RAM với hệ điều hành. Tải nền và nhiệt độ có thể ảnh hưởng kết quả.
- KLD dùng 8 đoạn LogiX tổng hợp. Cửa tiếng Việt chỉ có 30 câu nên mỗi câu tương đương 3,33 điểm phần trăm. BF16 qua gate theo chuẩn so sánh tương đối với chính nó và vẫn sai 8 câu. Cửa context dài chưa đo.
- Sweep dùng một seed, cache đã warm-up và câu trả lời cố định 32 token. Với 20 request thành công, p95 theo nearest-rank là mẫu lớn thứ hai. Kết quả mô tả dải tải đã thử và đặc biệt phụ thuộc vào độ dài đầu ra, tỷ lệ trúng cache và nhịp đến.
