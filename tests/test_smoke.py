# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import struct

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

from options_risk_monitor import style


def test_bundled_font_is_found():
    style.use_style()
    path = font_manager.findfont(style.FONT, fallback_to_default=False)
    assert "SourceSans3" in path


def test_saved_figure_has_expected_width_and_author(tmp_path):
    style.use_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    style.save_figure(fig, "check", folder=tmp_path)
    plt.close(fig)

    png = (tmp_path / "check.png").read_bytes()
    width = struct.unpack(">I", png[16:20])[0]  # width field of the PNG header
    assert width == 1600

    for suffix in ("png", "pdf"):
        content = (tmp_path / f"check.{suffix}").read_bytes()
        assert style.AUTHOR.encode() in content
        assert b"matplotlib.org" not in content
    # Nothing reads an SVG, so none is written.
    assert not (tmp_path / "check.svg").exists()
