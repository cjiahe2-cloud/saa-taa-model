import pytest

from saataa import config


def test_single_policy_portfolio_from_investor_reference():
    cfg = config.load_saa_config()
    assert list(cfg["profiles"]) == [config.MAIN]
    assert cfg["profiles"][config.MAIN] == cfg["investor"]["reference"]
    assert config.portfolio_label(cfg["investor"]["reference"]) == "65/35"


def test_legacy_profiles_rejected(monkeypatch):
    monkeypatch.setattr(config, "load_yaml", lambda name: {"profiles": {}, "investor": {"reference": {}}})
    with pytest.raises(ValueError, match="retired"):
        config.load_saa_config()
