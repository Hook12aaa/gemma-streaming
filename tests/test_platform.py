import pytest

from gemma_streaming.system import platform as plat


def test_passes_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(plat.sys, "platform", "darwin")
    monkeypatch.setattr(plat.platform, "machine", lambda: "arm64")
    plat.require_apple_silicon()  # must not raise


@pytest.mark.parametrize("os_, arch", [("linux", "x86_64"), ("darwin", "x86_64")])
def test_exits_off_platform(monkeypatch, os_, arch):
    monkeypatch.setattr(plat.sys, "platform", os_)
    monkeypatch.setattr(plat.platform, "machine", lambda: arch)
    with pytest.raises(SystemExit) as e:
        plat.require_apple_silicon()
    assert "Apple Silicon" in str(e.value)
