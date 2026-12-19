from coincounter.models import CoinResult
from coincounter.summary import build_summary, coin_rows

from conftest import make_config


def coin(i, den_id, status="classified", value=None):
    return CoinResult(id=i, x=0, y=0, radius_px=10, diameter_px=20, diameter_mm=20.0,
                      denomination_id=den_id, label=(den_id or "?").upper(), value=value,
                      confidence=0.9, status=status)


def test_totals_use_exact_decimal_arithmetic():
    cfg = make_config(denominations=[
        {"id": "q", "label": "Q", "value": 0.1, "diameter_mm": 20},
        {"id": "w", "label": "W", "value": 0.2, "diameter_mm": 25},
    ])
    coins = [coin(1, "q"), coin(2, "q"), coin(3, "q"), coin(4, "w")]
    s = build_summary(coins, cfg)
    assert s["grand_total"] == 0.5          # 0.1*3 + 0.2 without float drift
    assert s["counted_coins"] == 4 and s["total_is_complete"]


def test_unclassified_and_ambiguous_make_total_incomplete():
    cfg = make_config()
    coins = [coin(1, "a"), coin(2, "b", status="ambiguous"), coin(3, None, status="unclassified")]
    s = build_summary(coins, cfg)
    assert s["unclassified"] == 1 and s["ambiguous"] == 1
    assert not s["total_is_complete"]
    assert s["grand_total"] == 1.5          # unclassified excluded, ambiguous included


def test_ambiguous_can_be_excluded():
    cfg = make_config(classify={"count_ambiguous": False})
    s = build_summary([coin(1, "b", status="ambiguous")], cfg)
    assert s["grand_total"] == 0.0 and s["ambiguous"] == 1


def test_uncalibrated_counted_separately():
    s = build_summary([coin(1, None, status="uncalibrated")], make_config())
    assert s["uncalibrated"] == 1 and s["grand_total"] == 0.0


def test_money_format_and_rows():
    cfg = make_config()
    assert cfg.money(7.5) == "7.50 TST"
    assert coin_rows([coin(1, "a")])[0]["label"] == "A"
