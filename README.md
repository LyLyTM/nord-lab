# nord-lab

Phòng thí nghiệm số học chính xác cho **kiểm định Neyman-orthogonal
kernel về bằng nhau của hai hàm hồi quy** (NORD): hai quần thể có phân
phối hiệp biến khác nhau, nuisance (hồi quy gộp `mu0`, propensity
`e0`) ước lượng bằng ML; pseudo-residual
`U = (Y - mu(X))(D - e(X))` có trung bình điều kiện
`E[U0|X] = e(X)(1-e(X)) tau(X)` với `tau = m1 - m0`, và độ lệch
RKHS `Delta = ||E[U0 Phi(X)]||` bằng 0 đúng khi hai hàm hồi quy bằng
nhau — theo Ao Sun và Paromita Dubey, *Neyman-Orthogonal Kernel Tests
for Equality of Regression Functions with Implications for Causal
Inference* ([arXiv:2612.25940](https://arxiv.org/abs/2612.25940), nộp
16/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Analogue hữu hạn tự dựng:
`X ∈ {0,1,2}` với xác suất gộp `(1/4,1/2,1/4)`, propensity hữu tỉ,
nhiễu hai điểm hữu tỉ có thể khác phương sai theo nhóm. Mọi kết quả
mức quần thể tính chính xác bằng `fractions.Fraction`; phân phối mẫu
hữu hạn của `T_n^2 = u'Ku/n` tại `n=6` liệt kê toàn bộ vector đếm đa
thức; size/power cỡ lớn là Monte Carlo có seed ghi rõ, hiệu chuẩn
bằng Gaussian multiplier bootstrap (eq. 8–9 của bài báo).

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–2.4: giả thuyết (1), overlap
chặt (Condition 1), partialling-out và pseudo-residual (2)–(3),
orthogonality (4), discrepancy RKHS (5)–(6) và Proposition 1, thống
kê `T_n^2 = u'Ku/n`, multiplier bootstrap (7)–(9), ứng dụng
CATE/LATE/RD (Mục 2.4). Chưa đọc lý thuyết hiệu chuẩn mẫu hữu hạn
Mục 3, power/minimax Mục 4, mô phỏng Mục 5, ứng dụng Mục 6 và phụ
lục; không số nào dưới đây tái lập mô phỏng của bài báo.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 24 test, ~16 giây
python3 benchmarks/bench_nord.py             # 15 bảng, ~82 giây
```

Không cần cài đặt; `pyproject.toml` chỉ để đóng gói.

## Nội dung chính (`nord_lab/core.py`)

- `Population`, `base_population`, `blind_population` — quần thể hữu
  hạn: propensity nghiêng theo odds `overlap`, nhiễu sd 1 (nhóm 0) /
  sd 2 (nhóm 1), tương phản đổi dấu `(1,-1,1)`.
- `cond_mean_u`, `moment`, `orthogonality_bias`, `naive_moment` —
  nhận dạng (3), đẳng thức orthogonality (4) chính xác, đối chứng
  moment plug-in không orthogonal (bias bậc nhất).
- `kernel_delta/const/linear/exp`, `delta2`, `score_second_moment` —
  discrepancy (5) theo kernel, `E[T_n^2] = E[u^2 k(X,X)] + (n-1)Delta^2`.
- `exact_law`, `exact_critical`, `law_power` — luật chính xác của
  `T_6^2` theo cách fit nuisance: oracle / cell gộp / chỉ-mu / chỉ-e /
  bão hòa theo `(x,d)`.
- `multiplier_moments`, `finite_b_pvalue_floor` — mô-men điều kiện
  chính xác của `(T_n^*)^2`, sàn p-value `1/(B+1)`.
- `late_attenuation`, `mc_test` — suy giảm theo compliance (LATE),
  MC size/power: oracle/cell/linear/cross-fit/split.

## Phát hiện chính

- **Đẳng thức tuyệt đối**: `E[U0|X] = e(1-e)tau` từng ô; bias
  orthogonal đúng bằng `E[h_mu h_e f]` (eq. 4) — sai số nuisance một
  phía (chỉ `mu` hoặc chỉ `e`) gây bias **đúng 0**; bias co theo
  `s^2` (`-7/4 -> -7/256` khi `s: 1 -> 1/8`) trong khi moment naive
  `E[(Y-mu)D f]` co theo `s` (`13/12 -> 13/96`), tỉ số naive/orth
  tăng 0,62 -> 4,95.
- **Kernel mù**: tương phản đổi dấu `tau=(1,-1,1)` cho
  `Delta^2 = 0` tuyệt đối với kernel hằng và kernel tuyến tính
  `1+xx'` (moment GCM vô hướng mù hoàn toàn), nhưng `3/128` với
  kernel delta và `5/512` với `exp(1/2)`; kernel càng rộng
  (`r: 1/8 -> 7/8`) `Delta^2` giảm đơn điệu `0,0197 -> 0,0021` tiến
  về giới hạn mù — chọn bandwidth là chọn hướng tương phản nhìn thấy.
- **Overlap suy giảm tín hiệu**: giữ `tau=1`, nghiêng odds propensity
  x99 hoặc /99 làm `Delta^2` sụp `0,0372 -> 0,00008` (gấp ~465 lần)
  dù `||tau||_2` không đổi; nhưng nhiễu `E[u^2k]` cũng sụp theo nên
  SNR tại n=100 chỉ giảm `5,60 -> 0,37` phía e->1 và `-> 0,15` phía
  e->0 — bất đối xứng vì phương sai nhóm 1 lớn hơn.
- **Null dị phương sai**: sd nhiễu 1 vs 2 vẫn `Delta^2 = 0` tuyệt đối
  mọi kernel, `Var(U0|X) = (2/3, 5/8, 4/9)` — kiểm định đúng giả
  thuyết trung bình điều kiện, không phải độc lập điều kiện.
- **Luật chính xác n=6**: `E[T_6^2] = 85/144` dưới null khớp công
  thức `diag + 5 Delta^2` tuyệt đối; ngưỡng alpha=0,10 cho size đúng
  `0,0974`, power `0,196` (tau=1), `0,440` (tau=2), `0,139` (đổi dấu).
- **Fit cùng mẫu**: cell gộp / chỉ-mu / chỉ-e cho **cùng một luật**
  chính xác của `T_6^2` (đẳng thức đại số từng ô), `E[T^2]` giảm
  `0,590 -> 0,336` so oracle; fit bão hòa theo `(x,d)` giết thống kê
  **tuyệt đối** (`T^2 = 0` với xác suất 1) — giới hạn overfit mà điều
  kiện phức tạp cục bộ của bài báo phải loại trừ.
- **MC n=100** (300 rep, B=99): size `0,050–0,057` mọi cách fit;
  power tau=1: oracle `0,87`, cell `0,85`, linear sai đặc tả `0,85`,
  cross-fit `0,83`, **split một lần chỉ `0,52`**; tương phản đổi dấu
  linear tụt `0,52` so cell `0,67` — sai đặc tả cắn đúng hướng kernel
  cần nhìn.
- **Tốc độ tách**: `tau = c/sqrt(n)` cho power gần như không đổi
  giữa n=100 và n=400 tại cùng c (`0,11/0,25/0,48/0,68` so
  `0,11/0,22/0,44/0,64`) — analogue của tốc độ minimax `1/sqrt(n)`.
- **LATE/RD**: `Delta^2` tỉ lệ bình phương compliance
  (`0,0372 -> 0,00037` tại compliance 0,1); cửa sổ RD hẹp
  (odds /19) giảm `Delta^2` còn `0,0018` — cả hai ứng dụng nhân quả
  trả giá suy giảm `e(1-e)` như nhau.

## English summary

Exact finite-population analogue of the NORD Neyman-orthogonal
kernel test (Sun & Dubey, arXiv:2612.25940): three-point covariate,
rational propensities and two-point group-specific noise, all
population quantities in `Fraction` arithmetic. Verified exactly:
the identification `E[U0|X]=e(1-e)tau`, the orthogonality identity
(eq. 4, one-sided nuisance error is exactly free, bias quadratic vs
linear for a naive plug-in moment), kernel blindness for
sign-changing contrasts (constant/linear kernels give Delta=0,
bandwidth interpolates toward blindness), overlap attenuation of
Delta at fixed tau, exact n=6 law of T^2 with exact size/power, and
the algebraic identity that pooled-cell / mu-only / e-only same-sample
fits yield identical statistics while saturated (x,d) fits kill the
statistic identically. Seeded Monte Carlo: nominal size for all
nuisance fits, single-split power loss (0.85 -> 0.52), and
c/sqrt(n) separation-rate scaling.

## Giấy phép

MIT.
