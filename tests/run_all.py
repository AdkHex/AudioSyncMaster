"""Run every Python test module and report a combined result.

Usage:  python tests/run_all.py                    every module
        python tests/run_all.py test_editor        one module
        python tests/run_all.py test_editor peaks  one module, tests whose name contains "peaks"
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

MODULES = [
    "test_correlate",
    "test_media",
    "test_analyze",
    "test_spots",
    "test_segments",
    "test_matching",
    "test_framerate",
    "test_ratechange",
    "test_tracks",
    "test_compare",
    "test_codecdelay",
    "test_preview",
    "test_mux",
    "test_bridge",
    "test_dubsync",
    "test_align",
    "test_measure_timeline",
    "test_editor",
    "test_lipsync",
    "test_voicefix",
    "test_delayonly",
    "test_subs_formats",
    "test_subs_tracks",
    "test_subs_retime",
    "test_subs_style",
    "test_subs_translate",
    "test_subs_packs",
    "test_subs_generate",
    "test_subs_sync",
    "test_subs_hdr",
    "test_subs_tonemap",
    "test_subs_pgs",
    "test_subs_ocr",
    "test_encode_formats",
    "test_encode_fps",
    "test_encode_commands",
    "test_encode_progress",
    "test_encode_atmos",
    "test_encode_flat71",
    "test_encode_settings",
    "test_encode_job",
    "test_encode_service",
    "test_encode_cli",
    "test_encode_import",
    "test_encode_eac3to",
]


def ensure_fixtures() -> None:
    manifest = os.path.join(HERE, "fixtures", "manifest.json")
    if os.path.exists(manifest):
        return
    print("Fixtures missing; generating them first...\n")
    spec = importlib.util.spec_from_file_location(
        "make_fixtures", os.path.join(HERE, "make_fixtures.py")
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.build()
    print()


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ensure_fixtures()

    total = failed = 0
    started = time.monotonic()
    only_module = sys.argv[1] if len(sys.argv) > 1 else None
    only_test = sys.argv[2] if len(sys.argv) > 2 else ""

    for name in MODULES:
        if only_module and name != only_module:
            continue
        print(f"{name}")
        module = load(name)
        tests = [
            value
            for key, value in sorted(vars(module).items())
            if key.startswith("test_") and callable(value) and only_test in key
        ]
        for test in tests:
            total += 1
            try:
                test()
                print(f"  PASS  {test.__name__}")
            except AssertionError as exc:
                failed += 1
                print(f"  FAIL  {test.__name__}\n        {exc}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"  ERROR {test.__name__}: {type(exc).__name__}: {exc}")
        print()

    elapsed = time.monotonic() - started
    print(f"{total - failed}/{total} passed in {elapsed:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
