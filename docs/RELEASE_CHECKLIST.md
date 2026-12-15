# Release checklist - VVTS MILP-DES

## Build artefact

- [ ] `dist/VVTS_MILP_DES/VVTS_MILP_DES.exe` ton tai.
- [ ] `release/VVTS_MILP_DES/VVTS_MILP_DES.exe` ton tai.
- [ ] CBC binary ton tai trong bundle.
- [ ] Khong co `*.mps`, `*.mst`, `*.sol` trong release.
- [ ] Khong co `.git`, `.pytest_cache`, `__pycache__`, test output trong release.
- [ ] `README.txt` ton tai trong release.

## Smoke test bang EXE

### A - Startup

- [ ] Mo `VVTS_MILP_DES.exe` bang double-click.
- [ ] Khong hien Terminal.
- [ ] Khong mo browser.
- [ ] MainWindow hien thi.
- [ ] Khong co loi startup.

### B - Single experiment 20 chuyen

- [ ] Sinh 20 flights.
- [ ] Chon `medium`.
- [ ] Chon 4 policies.
- [ ] Chay hoan thanh.
- [ ] Bang va bieu do hien thi.
- [ ] Rolling tab co du lieu.

### C - Monte Carlo

- [ ] 20 flights.
- [ ] Noise profiles `zero` va `medium`.
- [ ] 2 replications.
- [ ] 4 policies.
- [ ] Progress theo tong luot chay.
- [ ] Summary, CI va paired comparison hien thi.

### D - 100 chuyen

- [ ] Sinh 100 flights.
- [ ] Chon `medium`.
- [ ] 4 policies.
- [ ] Hoan thanh hoac solver status hop le.
- [ ] Bang va Gantt render duoc.
- [ ] GUI van phan hoi.

### E - Cancellation

- [ ] Chay Monte Carlo du lau.
- [ ] Bam `Dung`.
- [ ] Trang thai chuyen sang cancelling/cancelled.
- [ ] Khong crash.
- [ ] Co the chay lai.

### F - Export

- [ ] Xuat vao thu muc co khoang trang va ky tu tieng Viet.
- [ ] CSV mo duoc.
- [ ] Excel mo duoc.
- [ ] PNG mo duoc.
- [ ] JSON mo duoc.
- [ ] `export_manifest.json` ton tai.

### G - Input file

- [x] Doc CSV hop le. Verified 03/07/2026 via `SimulationService.load_input_data()` on
      `08_VVTS_Data/fr24_manual/vvts_2026-06-26_1700-1830/processed/vvts_app_input.csv`
      (50 dong, du 8 cot bat buoc, target trai deu 0-5340s) va ban `_enriched.csv`
      (50 dong, cot phu bi bo qua, khong loi).
- [x] CSV thieu cot bi bao loi ro. Verified 03/07/2026 bang
      `08_VVTS_Data/OpenSky/data/real/ontrol_eddf_2026-06-26_full-day/raw/flights_duplicates_removed.csv`
      (dinh dang ADS-B tho, khong co cot app) -> `SimulationValidationError`:
      "File du lieu thieu cot: ['earliest', 'id', 'latest', 'operation', 'recat', 'runway', 'target', 'weight']".
- [x] Ung dung tiep tuc hoat dong sau file loi. Verified bang code review
      `desktop/main_window.py::load_input_file()` — loi duoc bat trong try/except,
      goi `_show_user_error()` (QMessageBox canh bao), khong crash, `current_input_flights`
      giu nguyen gia tri truoc do. Chua verify truc tiep tren GUI that (sandbox khong co man hinh).

### H - Dong ung dung khi dang chay

- [ ] Dang chay thi dong cua so.
- [ ] Ung dung hoi xac nhan.
- [ ] Neu dong y, gui cancel.
- [ ] Khong de process mo coi.

## Clean Windows

Ghi ro ket qua:

```text
NOT VERIFIED ON CLEAN WINDOWS
```

neu chua kiem tra tren Windows Sandbox/may ao/may khac khong co Python.

Dieu kien can kiem tra:

- [ ] Khong co Python trong PATH.
- [ ] Khong cai PuLP/CBC rieng.
- [ ] Khong co repository source.
- [ ] Mo EXE truc tiep tu release folder.
- [ ] CBC van solve duoc.
- [ ] Export hoat dong.
