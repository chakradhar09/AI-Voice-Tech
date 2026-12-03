import re
from pathlib import Path

import pytest

from src.core import config as config_module

ROOT = Path(__file__).resolve().parents[1]


def test_env_example_holds_no_real_secrets() -> None:
    # Real keys were once committed in .env.example; placeholders only from here on.
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.split("#", 1)[0].strip()
        looks_secret = re.search(r"KEY|TOKEN|SECRET|PASSWORD", name)
        assert not (looks_secret and len(value) > 24 and " " not in value), f"{name} looks like a real secret"


@pytest.mark.parametrize(("raw", "expected"), [("", 0.008), ("  ", 0.008), ("0.02", 0.02)])
def test_empty_threshold_uses_the_default(monkeypatch: pytest.MonkeyPatch, raw: str, expected: float) -> None:
    monkeypatch.setenv("VAD_THRESHOLD", raw)  # .env.example ships VAD_THRESHOLD= empty
    assert config_module._float_env("VAD_THRESHOLD", 0.008) == expected


@pytest.mark.parametrize(("raw", "expected"), [("3", 3), (" 12 ", 12), ("Microphone Array (2- Realtek(R)", "Microphone Array (2- Realtek(R)"), ("", None)])
def test_mic_device_index_or_name(monkeypatch: pytest.MonkeyPatch, raw: str, expected: object) -> None:
    monkeypatch.setenv("MIC_DEVICE", raw)
    assert config_module._mic_device() == expected
