# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
PKGS = ROOT / "packages"

pathex = [
    str(PKGS / "lipi-data-mini"),
    str(PKGS / "lipi-data"),
    str(PKGS / "lipi-data-turbo"),
]

datas = [
    (str(PKGS / "lipi-data-mini" / "lipi_data_mini" / "data"), "lipi_data_mini/data"),
    (str(PKGS / "lipi-data" / "lipi_data" / "data"), "lipi_data/data"),
    (str(PKGS / "lipi-data-turbo" / "lipi_data_turbo" / "data"), "lipi_data_turbo/data"),
]
datas += collect_data_files("lipi")

hiddenimports = []
hiddenimports += collect_submodules("lipi")
hiddenimports += collect_submodules("pypdf")
hiddenimports += [
    "lipi_data_mini",
    "lipi_data_mini.analyzer",
    "lipi_data_mini.cli",
    "lipi_data_mini.engine",
    "lipi_data_mini.nlp",
    "lipi_data",
    "lipi_data.analytics",
    "lipi_data.cli",
    "lipi_data.composer",
    "lipi_data.engine",
    "lipi_data.ingestion",
    "lipi_data.phonetic",
    "lipi_data.script_bridge",
    "lipi_data.setup_helper",
    "lipi_data_turbo",
    "lipi_data_turbo.cli",
    "lipi_data_turbo.doc_intelligence",
    "lipi_data_turbo.engine",
    "lipi_data_turbo.executive_formatter",
    "lipi_data_turbo.flagship_nlp",
    "lipi_data_turbo.hybrid",
    "lipi_data_turbo.joins",
    "lipi_data_turbo.knowledge",
    "lipi_data_turbo.planner",
    "lipi_data_turbo.setup_helper",
    "lipi_data_turbo.verifier",
]

a = Analysis(
    ["gen4_studio.py"],
    pathex=pathex,
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "transformers", "sentence_transformers", "ctranslate2", "argostranslate", "scipy", "pandas"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="LipiGen4Studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
