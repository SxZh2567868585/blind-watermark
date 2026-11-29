# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 单文件打包配置。

用法（工程根目录）：
    pyinstaller --clean --noconfirm build.spec
产物：
    dist/盲水印工具.exe
"""

import os

block_cipher = None

a = Analysis(
    ["launch.py"],
    pathex=[os.path.abspath(".")],
    binaries=[],
    datas=[("assets/app.ico", "assets")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # 排除与 PySide6 冲突 / 用不到的第三方 Qt 绑定与科学计算栈
    excludes=[
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "matplotlib",
        "scipy",
        "pandas",
        "IPython",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="盲水印工具",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/app.ico",
)
