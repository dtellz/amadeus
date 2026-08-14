from pathlib import Path

from app.inference.mlx_serve import discover_mlx_serve, parse_version_report


def test_version_report_parses_runtime_and_mlx():
    version, mlx = parse_version_report(
        "mlx-serve 26.8.6\nmlx 0.32.0\nmlx-c 0.6.0\n"
    )
    assert version == (26, 8, 6)
    assert mlx == "0.32.0"


def test_version_report_rejects_unstructured_output():
    version, mlx = parse_version_report("not the native runtime")
    assert version is None
    assert mlx is None


def test_configured_missing_binary_is_not_silently_replaced(tmp_path):
    assert discover_mlx_serve(tmp_path / "missing") is None

