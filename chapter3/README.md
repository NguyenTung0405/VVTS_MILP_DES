# Chapter 3 v3 — MILP–DES implementation

Triển khai đúng theo `Chuong3_v3.docx`. Phạm vi khóa:

- 50 chuyến: 24 ARR hạ cánh 25R + 26 DEP cất cánh 25L, lập lịch một lần.
- Chỉ so sánh FCFS và MILP. **Không** rolling horizon, **không** CPS,
  **không** boundary state / fixed_schedule, **không** tối ưu sân đỗ.
- Mở rộng chính: chuyến đến cắt ngang 25L sau khi hạ cánh 25R (R5).

Mã cũ trong `models/` được giữ nguyên để tham khảo; luồng thực nghiệm
mới trong `chapter3/` **không** gọi các phần rolling-horizon/CPS.

## Tệp

| Tệp | Vai trò |
|---|---|
| `params.py` | Tham số Bảng 3.1 + Big-M theo cặp (mục 3.4.6) |
| `dataset.py` | Hai kịch bản 50 chuyến (E=T, L=T+600): **`vvts` chính** (FR24 thực, `08_VVTS_Data/.../vvts_app_input.csv`) và `synthetic_stress` (FL000, chỉ là stress test tổng hợp) |
| `milp.py` | MILP R1–R5, PuLP + CBC, đọc MIP gap từ log CBC |
| `fcfs.py` | FCFS mở rộng có xếp khe cắt ngang (mục 3.5.1) |
| `des.py` | DES SimPy: 25L là MỘT tài nguyên vật lý chung (mục 3.6) |
| `verify.py` | Bộ kiểm tra độc lập, không phụ thuộc PuLP (mục 3.7) |
| `experiments.py` | 3 thực nghiệm + KPI (mục 10) |
| `run_experiments.py` | CLI: `python -m chapter3.run_experiments` |
| `../validation/test_chapter3_model.py` | Test 1–4 bắt buộc |

## Đối chiếu mô hình ↔ mã (hợp đồng Bảng 3.3)

| Thành phần | Vị trí trong mã |
|---|---|
| Hàm mục tiêu (3.1) | `milp.py`: `lpSum(w[i]*d[i]) + lam*lpSum(w[i]*q[i])` |
| R1 (3.2) | cận `lowBound/upBound` của biến `t_i` |
| R2 (3.3) | ràng buộc `delay_def_i` |
| R3 (3.4)–(3.5) | cặp `wake_fwd_i_j`, `wake_bwd_i_j`; Δij = max(s_ij, ROT_i) |
| R4 (3.6)–(3.7) | cặp `cross_fwd_i_j`, `cross_bwd_i_j` với biến `z_ij` |
| R5a (3.8) | đẳng thức `xing_def_i`; cận của `q_i` ∈ [0, W_cross] |
| R5b (3.9)–(3.10) | cặp `xing_dep_fwd_i_j`, `xing_dep_bwd_i_j` với biến `x_ij` |
| R5c (3.11)–(3.12) | cặp `xing_seq_fwd_i_k`, `xing_seq_bwd_i_k` (tái dùng `y_ik`) |
| Big-M theo cặp | `params.big_m(fw_i, fw_j, family, p)` từ E, L, ROT, δ, W_cross |

Kích thước mô hình cơ sở (đã xác nhận bằng test): **1997 biến**
(148 liên tục + 1849 nhị phân: y=601, z=624, x=624) và **4324 ràng buộc**
(R2 50, R3 1202, R4 1248, R5a 24, R5b 1248, R5c 552) — khớp Bảng 3.2.

## Hai khái niệm 60/45 KHÔNG được trộn

- `SEP_ARR_BEFORE_DEP = 60`, `SEP_DEP_BEFORE_ARR = 45` (từ
  `config.CROSS_RWY_SEP`) → **R4**: phân cách khai thác giữa thời điểm
  hạ cánh 25R và thời điểm cất cánh 25L (start-to-start).
- `CROSSING_DURATION = 45` → **R5**: thời gian chiếm dụng vật lý 25L của
  một lượt cắt ngang (AIP VVTS).
- `TAXI_TO_CROSSING_DELTA = 90`, `MAX_CROSSING_WAIT = 300`,
  `CROSSING_WAIT_WEIGHT = 1` — tham số kịch bản R5.

## Chuỗi sự kiện chuyến đến

`t_i` (qua ngưỡng 25R) → chiếm 25R trong `ROT_i` → lăn `δ=90s` → chờ
`q_i ≤ 300s` → `c_i = t_i + ROT_i + δ + q_i` → chiếm 25L trong `τ=45s`.

Khoảng chiếm dụng 25L: cắt ngang `[c_i, c_i+45]`, cất cánh
`[t_j, t_j+ROT_j]` — tuyệt đối không chồng lấn (kiểm bằng `verify.py`
và bằng tài nguyên capacity-1 trong DES).

## Chạy

```bash
# kiểm thử bắt buộc (Test 1–4)
python -m pytest validation/test_chapter3_model.py -q

# thực nghiệm chính (VVTS/FR24) → results_chapter3/vvts/
python -m chapter3.run_experiments --reps 100 --sigma 60

# kịch bản căng thẳng tổng hợp → results_chapter3/synthetic_stress/
python -m chapter3.run_experiments --scenario synthetic_stress
```

Lưu ý diễn giải: kết quả nào là incumbent hết giờ (feasible_timeout) thì
không so sánh chéo giữa các cấu hình (có/không R5) — summary.json
tự chèn `_note` cảnh báo trong trường hợp đó.
