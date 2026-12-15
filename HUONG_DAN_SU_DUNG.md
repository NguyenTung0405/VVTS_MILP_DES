# HỆ THỐNG LẬP LỊCH VÀ MÔ PHỎNG KHAI THÁC ĐƯỜNG BĂNG VVTS – MILP–DES

Hướng dẫn sử dụng nhanh (`VVTS_MILP_DES.exe`) — phiên bản trình diễn
**final7**.

## 0. Bản đóng gói (PyInstaller onedir)

Đây là bản **onedir**: `VVTS_MILP_DES.exe` chỉ chạy được khi nằm cùng
thư mục `_internal` đi kèm. Khi bàn giao/sao chép, **phải chép toàn bộ
thư mục `dist_app_final7\VVTS_MILP_DES`** (EXE + `_internal` + tài liệu),
không chép riêng file EXE.

## 1. Khởi động

Mở `VVTS_MILP_DES.exe` (trong thư mục nói trên). Ứng dụng tự nạp bộ dữ liệu VVTS mặc định gồm
**50 chuyến (24 ARR hạ cánh 25R, 26 DEP cất cánh 25L)**, tái dựng từ
FR24 (VVTS, 26/06/2026, 17:00–18:30).

> Lưu ý dữ liệu: phân công ARR→25R và DEP→25L là **giả định kịch bản
> khai thác phân luồng**, không phải đường băng quan sát trực tiếp từ FR24.

Muốn dùng dữ liệu khác: bấm **"Chọn tệp CSV khác…"**. Tệp phải có các cột
`id, recat, operation, runway, earliest, target, latest` (giây), ARR→25R,
DEP→25L, `earliest ≤ target ≤ latest`. Ứng dụng kiểm tra cấu trúc trước
khi cho giải.

## 2. Lập lịch

- **Lập lịch FCFS** — phương án đối chứng đến trước phục vụ trước, có xếp
  khe cắt ngang 25L.
- **Tối ưu MILP** — bộ giải CBC chạy nền (giao diện không bị treo).
- **Chạy và so sánh cả hai** — khuyến nghị dùng nút này.

Kịch bản: lập lịch theo **R1–R5**, λ = 1.

## 3. Xem kết quả

- **Bảng lịch**: từng chuyến với T_i, t_i, d_i và (cho ARR) thời điểm cắt
  25L c_i, thời gian chờ cắt q_i. Chuyển FCFS/MILP bằng ô "Hiển thị lịch".
- **KPI & So sánh**: tổng/trung bình/lớn nhất/P95 độ trễ, chờ cắt, mức
  giảm MILP so với FCFS, trạng thái CBC, thời gian giải, MIP gap, số
  biến/ràng buộc, số vi phạm kiểm chứng; kèm biểu đồ cột so sánh.
- **Biểu đồ Gantt**: chiếm dụng 25R/25L, phân biệt hạ cánh, cất cánh và
  cắt ngang 25L (đơn vị giây).
- **DES / Monte Carlo**: bảng kiểm chứng không nhiễu, kết quả cấp chuyến,
  các thẻ KPI, hai biểu đồ phân bố, bảng từng lần lặp và một lần DES có
  nhiễu cụ thể.

## 4. DES

- **Kiểm chứng không nhiễu**: DES thực thi đúng lịch kế hoạch; lịch khả
  thi phải tái hiện chính xác với 0 chồng lấn 25L và 0 vượt W_cross.
- **Mô phỏng Monte Carlo có nhiễu**: nhập σ ETA (giây), seed và từ **2 đến
  100 lần lặp** (mặc định 100). Mỗi lần lặp dùng **cùng seed/noise map cho
  cả FCFS và MILP** (thiết kế ghép cặp); báo cáo chênh lệch ghép cặp với
  **CI 95% Student-t**. Giới hạn 100 lần bảo đảm bậc tự do nằm trong bảng
  tra Student-t của ứng dụng.
  Giao diện đánh số lần lặp từ **1 đến N**; CSV giữ chỉ số nội bộ từ 0 để
  bảo toàn khả năng tái lập seed. Kết quả từng lần lặp tự lưu vào
  `monte_carlo_paired.csv`.

Khoảng tin cậy được ghi dưới dạng khoảng của **chênh lệch trung bình ghép
cặp**, ví dụ `[205,4; 283,0] giây`, thay vì chỉ ghi nửa khoảng `±38,8 giây`.

DES chỉ thực thi và kiểm chứng lịch — không tối ưu lại lịch.

## 5. Xuất kết quả

Kết quả ghi vào thư mục `ket_qua` **cạnh file EXE** (đổi bằng nút
"Chọn thư mục kết quả…"):

- `lich_fcfs.csv`, `lich_milp.csv` — bảng lịch;
- `kpi.csv`, `kpi.json` — chỉ tiêu;
- `monte_carlo_paired.csv` — từng lần lặp Monte Carlo;
- `bieu_do_gantt.png`, `bieu_do_kpi.png` — hình cho báo cáo.
- `bieu_do_mc_phan_bo.png`, `bieu_do_mc_chenh_lech.png` — hai biểu đồ
  Monte Carlo.

## 6. Tự kiểm tra

```
VVTS_MILP_DES.exe --self-test
```

Tự chạy chuỗi kiểm tra (dữ liệu 50 chuyến, FCFS = 1362, MILP = 841 tối ưu
gap 0, verify sạch, DES không nhiễu 0 chồng lấn, xuất CSV/PNG) và ghi
`ket_qua/self_test_result.json`. Mã thoát 0 = đạt.

## 7. Phạm vi

Ứng dụng chỉ gồm FCFS và MILP một lần giải với ràng buộc cắt ngang 25L
(**R1–R5**). Không có rolling horizon, không CPS, không fixed-time — đúng
phạm vi mô hình đã nghiệm thu.

> Ghi chú kỹ thuật: R6 từng được khảo sát như một ràng buộc độ nhạy nhưng
> không kích hoạt trong kịch bản cơ sở; chức năng này được loại khỏi phiên
> bản bàn giao để thống nhất với phạm vi mô hình R1–R5.
