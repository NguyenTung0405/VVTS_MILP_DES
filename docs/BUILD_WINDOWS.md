# Build Windows - VVTS MILP-DES

## Muc tieu

Build desktop PySide6 thanh ban onedir:

```text
dist/VVTS_MILP_DES/VVTS_MILP_DES.exe
```

Nguoi dung cuoi khong can cai Python, PuLP hoac CBC rieng.

## Moi truong build

- Windows 10/11 64-bit
- Python 3.11 64-bit
- Dependency runtime trong `requirements.txt`
- Dependency build trong `requirements-build.txt`

## Cai dependency build

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-build.txt
```

## Lenh build

```powershell
.\build_windows.ps1
```

Script se:

1. Kiem tra Windows, Python, PyInstaller.
2. Kiem tra CBC cua PuLP trong moi truong build.
3. Xoa `build/` va `dist/` cu.
4. Chay packaging validation tests.
5. Chay `python -m PyInstaller --clean --noconfirm VVTS_MILP_DES.spec`.
6. Kiem tra `VVTS_MILP_DES.exe`.
7. Kiem tra CBC trong bundle.
8. Tao `release/VVTS_MILP_DES/README.txt`.

## Chien luoc PyInstaller

Ban chinh dung:

```text
--onedir --windowed
```

`onedir` duoc uu tien vi PySide6, Matplotlib, pandas, PuLP va CBC on dinh hon so voi `onefile`.

## CBC

Build lay CBC tu PuLP:

```text
pulp/solverdir/cbc/win/i64/cbc.exe
```

Khi chay source, solver dung CBC cua PuLP trong Python environment.

Khi chay frozen, solver tim CBC trong bundle PyInstaller va truyen duong dan do cho PuLP `COIN_CMD`.

## Log startup

Ban windowed khong co console. Neu loi khoi dong, traceback duoc ghi tai:

```text
%LOCALAPPDATA%\VVTS_MILP_DES\logs\startup.log
```

## Clean build

```powershell
.\clean_build.ps1
```

Lenh nay xoa `build/`, `dist/`, `release/` va CBC temporary artefacts `*.mps`, `*.mst`, `*.sol`.
