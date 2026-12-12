"""Regression tests for Iteration 07 Group 4: trading, validation, currency, OrderManager, types, and helpers."""

from __future__ import annotations

import struct
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import mock_send, serialize_record

from pymt5._order_manager import OrderManager, OrderState
from pymt5._trading import _TradingMixin
from pymt5.client import MT5WebClient
from pymt5.constants import (
    CMD_GET_POSITIONS_ORDERS,
    CMD_GET_TRADE_HISTORY,
    ORDER_TYPE_BUY,
    ORDER_TYPE_BUY_STOP_LIMIT,
    ORDER_TYPE_SELL,
    ORDER_TYPE_SELL_STOP_LIMIT,
    TRADE_ACTION_DEAL,
    TRADE_ACTION_MODIFY,
    TRADE_ACTION_PENDING,
    TRADE_ACTION_REMOVE,
    TRADE_RETCODE_DONE,
    TRADE_RETCODE_DONE_PARTIAL,
    TRADE_RETCODE_ERROR,
    TRADE_RETCODE_INVALID_PRICE,
    TRADE_RETCODE_INVALID_STOPS,
    TRADE_RETCODE_INVALID_VOLUME,
    TRADE_RETCODE_NO_MONEY,
    TRADE_RETCODE_PLACED,
)
from pymt5.exceptions import ProtocolError, ValidationError
from pymt5.helpers import pad_ascii, pad_bytes, truncate_ascii
from pymt5.protocol import SeriesCodec
from pymt5.schemas import (
    BOOK_LEVEL_FIELD_NAMES,
    DEAL_FIELD_NAMES,
    DEAL_SCHEMA,
    ORDER_FIELD_NAMES,
    ORDER_SCHEMA,
    POSITION_FIELD_NAMES,
    POSITION_SCHEMA,
    SYMBOL_GROUP_FIELD_NAMES,
    TICK_FIELD_NAMES,
    TRADE_RESULT_RESPONSE_FIELD_NAMES,
    TRADE_RESULT_RESPONSE_SCHEMA,
)
from pymt5.transport import CommandResult
from pymt5.types import (
    AccountDocument,
    AccountOpeningRequest,
    BookLevelRecord,
    DealRecord,
    DemoAccountRequest,
    OpenAccountResult,
    OrderRecord,
    PositionRecord,
    RealAccountRequest,
    SymbolGroupRecord,
    SymbolInfo,
    TickRecord,
    TradeResult,
)


def _make_client(make_build_client) -> MT5WebClient:
    client = make_build_client(ready=True)
    client.transport.send_command = mock_send()
    return client


def _symbol_info(
    *,
    trade_stops_level: int = 20,
    point: float = 0.0001,
    trade_calc_mode: int = 0,
    contract_size: float = 100000.0,
    currency_margin: str = "EUR",
) -> dict[str, object]:
    return {
        "trade_symbol": "EURUSD",
        "digits": 5,
        "trade_calc_mode": trade_calc_mode,
        "currency_profit": "USD",
        "currency_margin": currency_margin,
        "contract_size": contract_size,
        "tick_size": 0.00001,
        "tick_value": 1.0,
        "point": point,
        "trade_mode": 4,
        "volume_min": 0.01,
        "volume_max": 100.0,
        "volume_step": 0.01,
        "trade_stops_level": trade_stops_level,
        "filling_mode": 3,
    }


# =====================================================================
# 26.6 (S4-01): Finite positive validation
# =====================================================================


class TestFiniteValidation:
    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), 0, 0.0, -1.0, True, False])
    def test_validate_volume_rejects_non_finite_and_non_positive(self, bad_value: float | bool) -> None:
        from pymt5._validation import validate_volume

        with pytest.raises(ValidationError, match="volume must be a finite value > 0"):
            validate_volume(bad_value)

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), 0, 0.0, -0.5, True, False])
    def test_validate_price_rejects_non_finite_and_non_positive(self, bad_value: float | bool) -> None:
        from pymt5._validation import validate_price

        with pytest.raises(ValidationError, match="stop_loss must be a finite value > 0"):
            validate_price(bad_value, name="stop_loss")


# =====================================================================
# 28.1 (S4-02): Stop-Limit independent reference price & stop checks
# =====================================================================


class TestStopLimitOrderCheck:
    async def test_resolve_reference_price_uses_market_quote_for_stop_limit(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        info = _symbol_info()
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})

        buy_req = {
            "action": TRADE_ACTION_PENDING,
            "symbol": "EURUSD",
            "type": ORDER_TYPE_BUY_STOP_LIMIT,
            "price_order": 1.1030,
            "price_trigger": 1.1050,
        }
        sell_req = {
            "action": TRADE_ACTION_PENDING,
            "symbol": "EURUSD",
            "type": ORDER_TYPE_SELL_STOP_LIMIT,
            "price_order": 1.0970,
            "price_trigger": 1.0950,
        }
        assert await client._resolve_order_check_price(buy_req, info) == pytest.approx(1.1000)
        assert await client._resolve_order_check_price(sell_req, info) == pytest.approx(1.0998)

        client.symbol_info_tick = MagicMock(return_value=None)
        assert await client._resolve_order_check_price(buy_req, info) == pytest.approx(1.1030)
        assert await client._resolve_order_check_price(sell_req, info) == pytest.approx(1.0970)

    async def test_buy_and_sell_stop_limit_valid_with_stops_level(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=20, point=0.0001))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=100.0)

        # Notice sl=1.1005 is only 5 pips from ask=1.1000, but 25 pips (>= 20) from limit=1.1030.
        buy_res = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY_STOP_LIMIT,
                "volume": 0.1,
                "price": 1.1050,
                "stoplimit": 1.1030,
                "sl": 1.1005,
                "tp": 1.1060,
            }
        )
        assert buy_res["retcode"] == 0

        # Notice sl=1.0995 is only 3 pips from bid=1.0998, but 25 pips (>= 20) from limit=1.0970.
        sell_res = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_SELL_STOP_LIMIT,
                "volume": 0.1,
                "price": 1.0950,
                "stoplimit": 1.0970,
                "sl": 1.0995,
                "tp": 1.0940,
            }
        )
        assert sell_res["retcode"] == 0

    @pytest.mark.parametrize(
        ("order_type", "price", "stoplimit", "sl", "tp", "stops_level"),
        [
            # Buy stop-limit trigger too close / wrong side of ask (1.1000)
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.1010, 1.1030, 0.0, 0.0, 20),
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.0990, 1.1030, 0.0, 0.0, 20),
            # Buy stop-limit SL/TP too close or wrong direction relative to stoplimit (1.1030)
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.1050, 1.1030, 1.1020, 0.0, 20),
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.1050, 1.1030, 1.1040, 0.0, 0),
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.1050, 1.1030, 0.0, 1.1040, 20),
            (ORDER_TYPE_BUY_STOP_LIMIT, 1.1050, 1.1030, 0.0, 1.1020, 0),
            # Sell stop-limit trigger too close / wrong side of bid (1.0998)
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.0985, 1.0970, 0.0, 0.0, 20),
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.1010, 1.0970, 0.0, 0.0, 20),
            # Sell stop-limit SL/TP too close or wrong direction relative to stoplimit (1.0970)
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.0950, 1.0970, 1.0980, 0.0, 20),
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.0950, 1.0970, 1.0960, 0.0, 0),
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.0950, 1.0970, 0.0, 1.0960, 20),
            (ORDER_TYPE_SELL_STOP_LIMIT, 1.0950, 1.0970, 0.0, 1.0980, 0),
        ],
    )
    async def test_stop_limit_rejects_invalid_trigger_or_stops(
        self,
        make_build_client,
        order_type: int,
        price: float,
        stoplimit: float,
        sl: float,
        tp: float,
        stops_level: int,
    ) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=stops_level, point=0.0001))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=100.0)

        res = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": order_type,
                "volume": 0.1,
                "price": price,
                "stoplimit": stoplimit,
                "sl": sl,
                "tp": tp,
            }
        )
        assert res["retcode"] == TRADE_RETCODE_INVALID_STOPS

    async def test_stop_limit_missing_trigger_price_and_no_tick_fallback(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        info = _symbol_info(trade_stops_level=20, point=0.0001)
        client.symbol_info = AsyncMock(return_value=info)
        client.symbol_info_tick = MagicMock(return_value=None)
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=100.0)

        missing_trigger = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY_STOP_LIMIT,
                "volume": 0.1,
                "price": 0.0,
                "stoplimit": 1.1030,
            }
        )
        assert missing_trigger["retcode"] == TRADE_RETCODE_INVALID_PRICE

        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        missing_limit = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY_STOP_LIMIT,
                "volume": 0.1,
                "price": 1.1050,
                "stoplimit": 0.0,
            }
        )
        assert missing_limit["retcode"] == TRADE_RETCODE_INVALID_PRICE
        client.symbol_info_tick = MagicMock(return_value=None)

        # Without tick in cache, sl/tp still validated against stoplimit and order succeeds.
        no_tick_valid = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY_STOP_LIMIT,
                "volume": 0.1,
                "price": 1.1050,
                "stoplimit": 1.1030,
                "sl": 1.1000,
                "tp": 1.1080,
            }
        )
        assert no_tick_valid["retcode"] == 0

        # Direct stop-limit helper fallback to price_trigger when price_order is absent.
        err = client._validate_order_stops(
            info,
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY_STOP_LIMIT,
                "price_order": 0.0,
                "price_trigger": 1.1050,
                "sl": 1.1040,
                "tp": 0.0,
            },
            1.1050,
        )
        assert err is not None


# =====================================================================
# 28.2 (S4-03): history_deals_get(ticket=...) filtering
# =====================================================================


class TestHistoryDealsTicketFilter:
    async def test_history_deals_get_filters_by_deal_ticket_not_trade_order(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.get_deals = AsyncMock(
            return_value=[
                {"deal": 10, "trade_order": 200, "trade_symbol": "EURUSD"},
                {"deal": 20, "trade_order": 10, "trade_symbol": "GBPUSD"},
                {"ticket": 30, "trade_order": 40, "trade_symbol": "USDJPY"},
                {"trade_order": 50, "trade_symbol": "AUDUSD"},
            ]
        )

        matched = await client.history_deals_get(ticket=10)
        assert matched == [{"deal": 10, "trade_order": 200, "trade_symbol": "EURUSD"}]
        assert await client.history_deals_get(ticket=200) == []
        assert await client.history_deals_get(ticket=30) == [
            {"ticket": 30, "trade_order": 40, "trade_symbol": "USDJPY"}
        ]
        assert await client.history_deals_get(ticket=50) == []
        assert await client.history_deals_get(ticket=0) == []


# =====================================================================
# 28.3 (S4-04): Zero equity & zero margin_free handling in order_check
# =====================================================================


class TestOrderCheckZeroEquityAndMarginFree:
    async def test_order_check_preserves_zero_equity(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=0))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 0.0, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=50.0)

        res = await client.order_check(
            {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": 0.1, "price": 1.1}
        )
        assert res["equity"] == 0.0
        assert res["margin_free"] == -50.0
        assert res["retcode"] == TRADE_RETCODE_NO_MONEY

    async def test_order_check_falls_back_only_when_equity_is_none(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=0))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": None, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=50.0)

        res = await client.order_check(
            {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": 0.1, "price": 1.1}
        )
        assert res["equity"] == 10000.0
        assert res["retcode"] == 0

    async def test_order_check_exception_path_preserves_zero_equity_and_margin_free(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client._normalize_order_request = MagicMock(side_effect=ValueError("boom"))
        client.get_account = AsyncMock(
            return_value={"balance": 10000.0, "equity": 0.0, "margin": 0.0, "margin_free": 0.0}
        )

        res = await client.order_check({"action": TRADE_ACTION_DEAL, "symbol": "EURUSD"})
        assert res["retcode"] == -99
        assert res["equity"] == 0.0
        assert res["margin_free"] == 0.0


# =====================================================================
# 28.4 (S4-05): Deterministic broker symbol matching in _currency.py
# =====================================================================


class TestCurrencyBrokerSymbolMatching:
    @pytest.mark.parametrize(
        ("symbols", "expected"),
        [
            (["EURUSD.pro"], "EURUSD.pro"),
            (["EURUSDm"], "EURUSDm"),
            (["mEURUSD"], "mEURUSD"),
            (["FX.EURUSD"], "FX.EURUSD"),
            (["EURUSD-ECN"], "EURUSD-ECN"),
            (["EUR_USD"], "EUR_USD"),
            (["EUR/USD"], "EUR/USD"),
            (["EUR#USD"], "EUR#USD"),
            (["EURUSD:raw"], "EURUSD:raw"),
            (["EUR.USD.pro"], "EUR.USD.pro"),
            (["FX.EUR.USD"], "FX.EUR.USD"),
            (["EURUSDmicro"], "EURUSDmicro"),
            (["EURUSDmini"], "EURUSDmini"),
            (["EURUSDstd"], "EURUSDstd"),
            (["EURUSDc"], "EURUSDc"),
            (["EURUSDi"], "EURUSDi"),
            (["EURUSDs"], "EURUSDs"),
            (["EURUSDz"], "EURUSDz"),
            (["fxEURUSD"], "fxEURUSD"),
            (["eurusd"], "eurusd"),
            (["EURUSDm.pro"], "EURUSDm.pro"),
            (["EURUSD", "EUR.USD", "EURUSD.pro"], "EURUSD"),
            (["EUR.USD", "EURUSD.pro"], "EUR.USD"),
            (["EURUSD.pro", "EURUSD-ECN"], "EURUSD-ECN"),
            (["EURUSDmicro", "EURUSDm"], "EURUSDm"),
            (["mEURUSD", "EURUSDm"], "EURUSDm"),
        ],
    )
    async def test_find_conversion_symbol_name_matches_broker_variants(
        self, make_build_client, symbols: list[str], expected: str
    ) -> None:
        client = _make_client(make_build_client)
        client._symbols = {name: SymbolInfo(name=name, symbol_id=idx + 1, digits=5) for idx, name in enumerate(symbols)}

        assert await client._find_conversion_symbol_name("EUR", "USD") == expected

    @pytest.mark.parametrize(
        ("symbols", "base", "quote"),
        [
            (["EURUSDX", "MYEURUSD", "EURUSDFORD", "EUR_STOCK_USD", "AAPL", "MSFT", "..."], "EUR", "USD"),
            (["EUR_USD_FX"], "EUR", "FX"),
            (["USDEUR"], "EUR", "USD"),
        ],
    )
    async def test_find_conversion_symbol_name_rejects_false_positives(
        self, make_build_client, symbols: list[str], base: str, quote: str
    ) -> None:
        client = _make_client(make_build_client)
        client._symbols = {name: SymbolInfo(name=name, symbol_id=idx + 1, digits=5) for idx, name in enumerate(symbols)}

        assert await client._find_conversion_symbol_name(base, quote) is None


# =====================================================================
# 28.5 / 28.6 / 28.7 (S4-06, S4-07, S4-08): OrderManager fixes
# =====================================================================


class TestOrderManagerHardening:
    @pytest.mark.parametrize(
        ("terminal_state_code", "terminal_state"),
        [
            (4, OrderState.FILLED),
            (2, OrderState.CANCELED),
            (5, OrderState.REJECTED),
            (6, OrderState.EXPIRED),
        ],
    )
    def test_terminal_states_ignore_out_of_order_and_duplicate_pushes(
        self, terminal_state_code: int, terminal_state: OrderState
    ) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))
        mgr.track_order(1, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)

        mgr.update_from_push({"order": 1, "order_state": terminal_state_code})
        assert mgr.get_order(1).state == terminal_state
        assert len(events) == 1

        # Out-of-order PLACED/PARTIAL and duplicate terminal pushes must be ignored.
        mgr.update_from_push({"order": 1, "order_state": 1, "volume_current": 1.0})
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": 0.5})
        mgr.update_from_push({"order": 1, "order_state": terminal_state_code})
        assert mgr.get_order(1).state == terminal_state
        assert len(events) == 1

        # Trade result after terminal state also does not regress or re-fire.
        mgr.update_from_trade_result({"order": 1, "retcode": TRADE_RETCODE_PLACED})
        assert mgr.get_order(1).state == terminal_state
        assert len(events) == 1

    def test_volume_current_validation_clamping_monotonicity_and_filled_completion(self) -> None:
        mgr = OrderManager()
        order = mgr.track_order(1, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)

        # Excess value (> 1.0) clamped to order.volume => filled=0.0
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": 5.0})
        assert order.filled_volume == pytest.approx(0.0)

        # Partial fill to 0.4 remaining => filled=0.6
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": 0.4})
        assert order.filled_volume == pytest.approx(0.6)

        # Out-of-order larger volume_current => filled stays monotonic at 0.6
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": 0.8})
        assert order.filled_volume == pytest.approx(0.6)

        # NaN / inf / None / bool / non-numeric string ignored safely
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": float("nan")})
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": float("inf")})
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": None})
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": True})
        mgr.update_from_push({"order": 1, "order_state": 3, "volume_current": "invalid"})
        assert order.filled_volume == pytest.approx(0.6)

        # Transition to FILLED without valid volume_current sets filled_volume = order.volume
        mgr.update_from_push({"order": 1, "order_state": 4, "volume_current": float("nan")})
        assert order.state == OrderState.FILLED
        assert order.filled_volume == pytest.approx(1.0)

        # Negative volume_current clamped to 0.0 => filled=volume
        order2 = mgr.track_order(2, "EURUSD", ORDER_TYPE_BUY, 2.0, 1.1)
        mgr.update_from_push({"order": 2, "order_state": 3, "volume_current": -1.0})
        assert order2.filled_volume == pytest.approx(2.0)

    def test_update_from_push_with_real_order_schema_dict(self) -> None:
        mgr = OrderManager()
        mgr.track_order(777, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)

        raw_partial = serialize_record(
            ORDER_SCHEMA,
            ORDER_FIELD_NAMES,
            {
                "trade_order": 777,
                "trade_symbol": "EURUSD",
                "order_state": 3,
                "volume_initial": 100_000_000,
                "volume_current": 25_000_000,
            },
        )
        push_partial = dict(zip(ORDER_FIELD_NAMES, SeriesCodec.parse(raw_partial, ORDER_SCHEMA)))
        mgr.update_from_push(push_partial)

        order = mgr.get_order(777)
        assert order is not None
        assert order.state == OrderState.PARTIALLY_FILLED
        assert order.filled_volume == pytest.approx(0.75)

        raw_filled = serialize_record(
            ORDER_SCHEMA,
            ORDER_FIELD_NAMES,
            {
                "trade_order": 777,
                "trade_symbol": "EURUSD",
                "order_state": 4,
                "volume_initial": 100_000_000,
                "volume_current": 0,
            },
        )
        push_filled = dict(zip(ORDER_FIELD_NAMES, SeriesCodec.parse(raw_filled, ORDER_SCHEMA)))
        mgr.update_from_push(push_filled)
        assert order.state == OrderState.FILLED
        assert order.filled_volume == pytest.approx(1.0)

    def test_update_from_trade_result_accepts_dataclass_and_trade_order_dict(self) -> None:
        mgr = OrderManager()
        mgr.track_order(101, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        tr = TradeResult(
            retcode=TRADE_RETCODE_DONE_PARTIAL,
            description="partial",
            success=True,
            order=101,
            volume=40_000_000,
            price=1.1025,
            comment="partial fill",
        )
        updated = mgr.update_from_trade_result(tr)
        assert updated is not None
        assert updated.state == OrderState.PARTIALLY_FILLED
        assert updated.filled_volume == pytest.approx(0.4)
        assert updated.fill_price == pytest.approx(1.1025)

        mgr.track_order(202, "GBPUSD", ORDER_TYPE_SELL, 0.5, 1.25)
        raw_resp = serialize_record(
            TRADE_RESULT_RESPONSE_SCHEMA,
            TRADE_RESULT_RESPONSE_FIELD_NAMES,
            {
                "retcode": TRADE_RETCODE_DONE,
                "trade_order": 202,
                "volume": 50_000_000,
                "price": 1.2505,
                "comment": "filled",
            },
        )
        decoded = dict(
            zip(TRADE_RESULT_RESPONSE_FIELD_NAMES, SeriesCodec.parse(raw_resp, TRADE_RESULT_RESPONSE_SCHEMA))
        )
        updated2 = mgr.update_from_trade_result(decoded)
        assert updated2 is not None
        assert updated2.state == OrderState.FILLED
        assert updated2.filled_volume == pytest.approx(0.5)
        assert updated2.fill_price == pytest.approx(1.2505)

    def test_retcode_zero_tracked_order_no_state_transition(self) -> None:
        mgr = OrderManager()
        mgr.track_order(42, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        updated = mgr.update_from_trade_result({"order": 42, "retcode": 0, "price": 1.105, "comment": "ack evidence"})
        assert updated is not None
        assert updated.state == OrderState.PENDING
        assert updated.fill_price == pytest.approx(1.105)
        assert updated.comment == "ack evidence"
        assert updated.raw["retcode"] == 0
        assert updated.raw["price"] == pytest.approx(1.105)

    def test_push_before_track_replays_after_track_and_fires_callback(self) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))
        mgr.update_from_push({"order": 555, "order_state": 3, "volume_current": 0.4})
        assert mgr.get_order(555) is None
        assert events == []
        order = mgr.track_order(555, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert order.state == OrderState.PARTIALLY_FILLED
        assert order.filled_volume == pytest.approx(0.6)
        assert events == [(555, OrderState.PENDING, OrderState.PARTIALLY_FILLED)]

    def test_trade_result_and_push_replay_in_global_arrival_order(self) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))
        mgr.update_from_trade_result(
            {"order": 600, "retcode": TRADE_RETCODE_DONE_PARTIAL, "volume": 0.3, "comment": "first"}
        )
        mgr.update_from_push({"order": 601, "order_state": 4})
        mgr.update_from_push({"order": 600, "order_state": 3, "volume_current": 0.5, "comment": "second-push"})
        mgr.update_from_trade_result({"order": 600, "retcode": TRADE_RETCODE_DONE, "price": 1.12, "comment": "third"})
        order = mgr.track_order(600, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert events == [
            (600, OrderState.PENDING, OrderState.PARTIALLY_FILLED),
            (600, OrderState.PARTIALLY_FILLED, OrderState.FILLED),
        ]
        assert order.state == OrderState.FILLED
        assert order.filled_volume == pytest.approx(1.0)
        assert order.fill_price == pytest.approx(1.12)
        assert order.comment == "third"
        # The interleaved entry for 601 was retained for its own later track.
        order601 = mgr.track_order(601, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert order601.state == OrderState.FILLED

    def test_event_buffer_bound_evicts_oldest_across_kinds(self) -> None:
        mgr = OrderManager()
        mgr.update_from_push({"order": 700, "order_state": 3, "volume_current": 0.4})
        for i in range(255):
            mgr.update_from_trade_result({"order": 1000 + i, "retcode": TRADE_RETCODE_PLACED})
        assert len(mgr._event_buffer) == 256
        mgr.update_from_trade_result({"order": 701, "retcode": TRADE_RETCODE_DONE, "price": 1.12, "comment": "kept"})
        assert len(mgr._event_buffer) == 256
        evicted = mgr.track_order(700, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert evicted.state == OrderState.PENDING
        assert evicted.filled_volume == pytest.approx(0.0)
        kept = mgr.track_order(701, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert kept.state == OrderState.FILLED
        assert kept.comment == "kept"

    def test_clear_clears_event_buffer_and_prevents_replay(self) -> None:
        mgr = OrderManager()
        mgr.update_from_push({"order": 800, "order_state": 4})
        mgr.track_order(801, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        mgr.clear()
        assert mgr.get_order(801) is None
        assert len(mgr._event_buffer) == 0
        order = mgr.track_order(800, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert order.state == OrderState.PENDING
        assert order.filled_volume == pytest.approx(0.0)

    def test_sync_from_snapshot_creates_and_updates_real_schema_order(self) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))

        def _decoded_order(values: dict[str, object]) -> dict[str, object]:
            raw = serialize_record(ORDER_SCHEMA, ORDER_FIELD_NAMES, values)
            return dict(zip(ORDER_FIELD_NAMES, SeriesCodec.parse(raw, ORDER_SCHEMA)))

        partial = _decoded_order(
            {
                "trade_order": 900,
                "trade_symbol": "EURUSD",
                "order_type": ORDER_TYPE_BUY,
                "price_order": 1.1,
                "price_current": 1.102,
                "price_sl": 1.09,
                "price_tp": 1.13,
                "volume_initial": 100_000_000,
                "volume_current": 25_000_000,
                "order_state": 3,
                "comment": "partial snapshot",
            }
        )
        mgr.sync_from_snapshot({"orders": [partial], "positions": []})
        order = mgr.get_order(900)
        assert order is not None
        assert order.order_id == 900
        assert order.symbol == "EURUSD"
        assert order.order_type == ORDER_TYPE_BUY
        assert order.volume == pytest.approx(1.0)
        assert order.price == pytest.approx(1.1)
        assert order.state == OrderState.PARTIALLY_FILLED
        assert order.filled_volume == pytest.approx(0.75)
        assert order.fill_price == pytest.approx(0.0)
        assert order.sl == pytest.approx(1.09)
        assert order.tp == pytest.approx(1.13)
        assert order.comment == "partial snapshot"
        assert order.raw["trade_order"] == 900
        assert order.raw["volume_initial"] == 100_000_000
        assert events == []

        filled = _decoded_order(
            {
                "trade_order": 900,
                "trade_symbol": "EURUSD",
                "order_type": ORDER_TYPE_BUY,
                "price_order": 1.1,
                "price_current": 1.103,
                "price_sl": 1.09,
                "price_tp": 1.13,
                "volume_initial": 100_000_000,
                "volume_current": 0,
                "order_state": 4,
                "comment": "filled snapshot",
            }
        )
        mgr.sync_from_snapshot({"orders": [filled], "positions": []})
        assert order.state == OrderState.FILLED
        assert order.filled_volume == pytest.approx(1.0)
        assert order.comment == "filled snapshot"
        assert events == [(900, OrderState.PARTIALLY_FILLED, OrderState.FILLED)]

    def test_sync_from_snapshot_expires_only_nonterminal_absent_from_both_when_complete(
        self,
    ) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))
        mgr.track_order(910, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        mgr.track_order(911, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        mgr.update_from_push({"order": 911, "order_state": 4})
        mgr.track_order(912, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        mgr.track_order(913, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        events.clear()

        mgr.sync_from_snapshot(
            {
                "orders": [{"trade_order": 913, "order_state": 1}],
                "positions": [{"trade_order": 912, "price_open": 1.11}],
            },
            complete=True,
        )
        assert mgr.get_order(910).state == OrderState.EXPIRED
        assert mgr.get_order(911).state == OrderState.FILLED
        assert mgr.get_order(912).state == OrderState.PENDING
        assert mgr.get_order(913).state == OrderState.PENDING
        assert events == [(910, OrderState.PENDING, OrderState.EXPIRED)]

    def test_sync_from_snapshot_incomplete_never_expires(self) -> None:
        mgr = OrderManager()
        events: list[tuple[int, OrderState, OrderState]] = []
        mgr.on_state_change(lambda o, old: events.append((o.order_id, old, o.state)))
        mgr.track_order(920, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        mgr.sync_from_snapshot({"orders": [], "positions": []})
        assert mgr.get_order(920).state == OrderState.PENDING
        mgr.sync_from_snapshot({})
        assert mgr.get_order(920).state == OrderState.PENDING
        assert events == []

    def test_sync_from_snapshot_position_presence_filled_evidence_prevents_expiry(self) -> None:
        mgr = OrderManager()
        mgr.track_order(930, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1, raw={"volume_initial": 100_000_000})
        mgr.sync_from_snapshot(
            {
                "orders": [],
                "positions": [
                    {"trade_order": 930, "trade_volume": 75_000_000, "price_open": 1.115, "profit": 12.5},
                    {"trade_order": 9999, "trade_volume": 10_000_000, "price_open": 1.2},
                ],
            },
            complete=True,
        )
        order = mgr.get_order(930)
        assert order is not None
        assert order.state == OrderState.PENDING
        assert order.filled_volume == pytest.approx(0.75)
        assert order.fill_price == pytest.approx(1.115)
        assert mgr.get_order(9999) is None

    def test_terminal_retrack_preserves_state_and_history_updates_descriptive(self) -> None:
        mgr = OrderManager()
        order = mgr.track_order(
            950, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1, sl=1.09, tp=1.13, comment="orig", raw={"keep": 1}
        )
        mgr.update_from_trade_result({"order": 950, "retcode": TRADE_RETCODE_DONE, "price": 1.105, "comment": "filled"})
        assert order.state == OrderState.FILLED
        assert order.filled_volume == pytest.approx(1.0)
        assert order.fill_price == pytest.approx(1.105)

        retracked = mgr.track_order(
            950,
            "GBPUSD",
            ORDER_TYPE_SELL,
            2.0,
            1.25,
            sl=1.20,
            tp=1.30,
            comment="retracked",
            raw={"extra": 2},
        )
        assert retracked is order
        assert retracked.order_id == 950
        assert retracked.symbol == "GBPUSD"
        assert retracked.order_type == ORDER_TYPE_SELL
        assert retracked.volume == pytest.approx(2.0)
        assert retracked.price == pytest.approx(1.25)
        assert retracked.state == OrderState.FILLED
        assert retracked.filled_volume == pytest.approx(1.0)
        assert retracked.fill_price == pytest.approx(1.105)
        assert retracked.sl == pytest.approx(1.20)
        assert retracked.tp == pytest.approx(1.30)
        assert retracked.comment == "retracked"
        assert retracked.raw["keep"] == 1
        assert retracked.raw["extra"] == 2

        again = mgr.track_order(950, "USDJPY", ORDER_TYPE_BUY, 0.5, 150.0)
        assert again is order
        assert again.symbol == "USDJPY"
        assert again.state == OrderState.FILLED
        assert again.filled_volume == pytest.approx(1.0)
        assert again.fill_price == pytest.approx(1.105)
        assert again.sl == pytest.approx(0.0)
        assert again.tp == pytest.approx(0.0)
        assert again.comment == ""
        assert again.raw["keep"] == 1

    def test_retcode_zero_untracked_buffers_and_replays_without_transition(self) -> None:
        mgr = OrderManager()
        assert mgr.update_from_trade_result({"order": 0, "retcode": 0, "price": 1.1, "comment": "ack"}) is None
        assert mgr.update_from_trade_result({"retcode": 0, "price": 1.1}) is None
        assert len(mgr._event_buffer) == 0

        assert (
            mgr.update_from_trade_result({"order": 940, "retcode": 0, "price": 1.106, "comment": "zero evidence"})
            is None
        )
        order = mgr.track_order(940, "EURUSD", ORDER_TYPE_BUY, 1.0, 1.1)
        assert order.state == OrderState.PENDING
        assert order.fill_price == pytest.approx(1.106)
        assert order.comment == "zero evidence"
        assert order.raw["retcode"] == 0
        assert order.raw["price"] == pytest.approx(1.106)
        assert order.raw["comment"] == "zero evidence"
        assert len(mgr._event_buffer) == 0


# =====================================================================
# 28.8 (S4-09): Short body / truncation guards in _trading.py
# =====================================================================


class TestTradingShortBodyAndTruncation:
    @pytest.mark.parametrize("short_body", [b"", b"\x01", b"\x01\x00", b"\x01\x00\x00"])
    async def test_short_bodies_do_not_raise_struct_error(self, make_build_client, short_body: bytes) -> None:
        client = _make_client(make_build_client)

        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_GET_POSITIONS_ORDERS, code=0, body=short_body)
        )
        assert await client.get_positions_and_orders() == {"positions": [], "orders": []}

        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_GET_TRADE_HISTORY, code=0, body=short_body)
        )
        assert await client.get_trade_history() == {"deals": [], "orders": []}

        tr = client._parse_trade_response(short_body, "EURUSD", TRADE_ACTION_DEAL, 100)
        assert tr.retcode == -1
        assert tr.success is False

    async def test_truncated_positions_and_deals_raise_protocol_error(self, make_build_client) -> None:
        client = _make_client(make_build_client)

        pos_bytes = serialize_record(POSITION_SCHEMA, POSITION_FIELD_NAMES, {"position_id": 11})
        # Header claims 2 positions, but 2nd position is truncated (would look like order_count=999 if parsed).
        truncated_pos_body = struct.pack("<I", 2) + pos_bytes + struct.pack("<I", 999) + b"\x00" * 10
        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_GET_POSITIONS_ORDERS, code=0, body=truncated_pos_body)
        )
        with pytest.raises(ProtocolError):
            await client.get_positions_and_orders()

        deal_bytes = serialize_record(DEAL_SCHEMA, DEAL_FIELD_NAMES, {"deal": 22})
        truncated_deal_body = struct.pack("<I", 2) + deal_bytes + struct.pack("<I", 999) + b"\x00" * 10
        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_GET_TRADE_HISTORY, code=0, body=truncated_deal_body)
        )
        with pytest.raises(ProtocolError):
            await client.get_trade_history()


# =====================================================================
# 28.9 (S4-10): uint64 overflow & finite price checks
# =====================================================================


class TestOrderSendAndTradeRequestLimits:
    @pytest.mark.parametrize(
        "bad_volume",
        [-0.01, 0.0, float("nan"), float("inf"), float("-inf"), 1e12, 1e-12],
    )
    async def test_order_send_rejects_invalid_and_overflow_volumes(self, make_build_client, bad_volume: float) -> None:
        client = _make_client(make_build_client)
        with pytest.raises(ValidationError):
            await client.order_send({"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "volume": bad_volume})
        client.transport.send_command.assert_not_awaited()

    async def test_order_send_allows_non_volume_actions_and_rejects_nonfinite_prices(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.transport.send_command = mock_send(
            return_value=CommandResult(command=12, code=0, body=struct.pack("<I", TRADE_RETCODE_DONE))
        )
        res = await client.order_send({"action": TRADE_ACTION_REMOVE, "order": 12345})
        assert res.retcode == TRADE_RETCODE_DONE

        for bad_field in ("price", "sl", "tp"):
            req = {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "volume": 0.1, bad_field: float("nan")}
            with pytest.raises(ValidationError):
                await client.order_send(req)

        with pytest.raises(ValidationError):
            await client.order_send(
                {
                    "action": TRADE_ACTION_PENDING,
                    "symbol": "EURUSD",
                    "type": ORDER_TYPE_BUY_STOP_LIMIT,
                    "volume": 0.1,
                    "price": float("inf"),
                    "stoplimit": 1.1,
                }
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"trade_action": TRADE_ACTION_DEAL, "volume": -1},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 0xFFFFFFFFFFFFFFFF + 1},
            {"trade_action": TRADE_ACTION_DEAL, "volume": True},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_order": float("nan")},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_trigger": float("inf")},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_sl": float("nan")},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_tp": float("-inf")},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_order": -1.0},
            {"trade_action": TRADE_ACTION_DEAL, "volume": 100, "price_trigger": -1.0},
            {"trade_action": TRADE_ACTION_MODIFY, "order": 123, "price_order": 0.0},
        ],
    )
    async def test_trade_request_rejects_uint64_overflow_and_bad_prices(
        self, make_build_client, kwargs: dict[str, object]
    ) -> None:
        client = _make_client(make_build_client)
        with pytest.raises(ValidationError):
            await client.trade_request(**kwargs)  # type: ignore[arg-type]
        client.transport.send_command.assert_not_awaited()

    async def test_order_check_rejects_non_finite_volume_and_prices(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info())
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0})

        bad_vol = await client.order_check(
            {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": float("nan")}
        )
        assert bad_vol["retcode"] == TRADE_RETCODE_INVALID_VOLUME

        bad_price = await client.order_check(
            {
                "action": TRADE_ACTION_PENDING,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY,
                "volume": 0.1,
                "price": float("inf"),
            }
        )
        assert bad_price["retcode"] == TRADE_RETCODE_INVALID_PRICE

        bad_stop = await client.order_check(
            {
                "action": TRADE_ACTION_DEAL,
                "symbol": "EURUSD",
                "type": ORDER_TYPE_BUY,
                "volume": 0.1,
                "price": 1.1,
                "sl": float("nan"),
            }
        )
        assert bad_stop["retcode"] == TRADE_RETCODE_INVALID_STOPS


# =====================================================================
# 28.10 (S4-11): Margin estimation failure propagation in order_check
# =====================================================================


class TestOrderCheckMarginFailurePropagation:
    async def test_order_check_propagates_real_margin_failure_and_preserves_last_error(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(contract_size=0.0, trade_stops_level=0))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(
            return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0, "currency": "USD", "leverage": 100}
        )

        res = await client.order_check(
            {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": 0.1, "price": 1.1}
        )
        assert res["retcode"] == TRADE_RETCODE_ERROR
        assert client.last_error()[0] == -14
        assert "contract_size" in client.last_error()[1]
        assert "contract_size" in res["comment"]

    async def test_order_check_sets_error_when_mocked_calc_margin_returns_none(self, make_build_client) -> None:
        client = _make_client(make_build_client)
        client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=0))
        client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
        client.get_account = AsyncMock(return_value={"balance": 10000.0, "equity": 10000.0, "margin": 0.0})
        client.order_calc_margin = AsyncMock(return_value=None)

        res = await client.order_check(
            {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": 0.1, "price": 1.1}
        )
        assert res["retcode"] == TRADE_RETCODE_ERROR
        assert client.last_error()[0] == TRADE_RETCODE_ERROR


# =====================================================================
# 28.11 (S4-12): Pre-validation in _order_helpers.py
# =====================================================================


class TestOrderHelpersPreValidation:
    async def test_close_position_validates_symbol_and_volume_before_querying_positions(
        self, make_build_client
    ) -> None:
        client = _make_client(make_build_client)
        client.get_positions = AsyncMock()

        with pytest.raises(ValidationError):
            await client.close_position("", 123, 0.1)
        with pytest.raises(ValidationError):
            await client.close_position("EURUSD", 123, -1.0)
        with pytest.raises(ValidationError):
            await client.close_position("EURUSD", 123, float("nan"))

        client.get_positions.assert_not_awaited()
        client.transport.send_command.assert_not_awaited()

    async def test_other_order_helpers_validate_symbol_and_price_before_sending(self, make_build_client) -> None:
        client = _make_client(make_build_client)

        with pytest.raises(ValidationError):
            await client.close_position_by("", 1, 2)
        with pytest.raises(ValidationError):
            await client.modify_position_sltp("", 1, sl=1.1)
        with pytest.raises(ValidationError):
            await client.modify_pending_order("", 1, 1.1)
        with pytest.raises(ValidationError):
            await client.modify_pending_order("EURUSD", 1, 0.0)
        with pytest.raises(ValidationError):
            await client.modify_pending_order("EURUSD", 1, float("nan"))
        with pytest.raises(ValidationError):
            await client.buy_limit("EURUSD", 0.1, 0.0)
        with pytest.raises(ValidationError):
            await client.buy_limit("EURUSD", 0.1, float("inf"))

        client.transport.send_command.assert_not_awaited()


# =====================================================================
# 28.12 (S5-06, S4-13) & 29.1 part 2 (S5-03): types.py & helpers.py
# =====================================================================


class TestTypesAndHelpersAlignment:
    def test_typed_dicts_match_schemas_keys(self) -> None:
        assert set(PositionRecord.__annotations__) == set(POSITION_FIELD_NAMES)
        assert set(DealRecord.__annotations__) == set(DEAL_FIELD_NAMES)
        assert set(SymbolGroupRecord.__annotations__) == set(SYMBOL_GROUP_FIELD_NAMES)
        assert set(OrderRecord.__annotations__) == set(ORDER_FIELD_NAMES)
        assert set(BookLevelRecord.__annotations__) == set(BOOK_LEVEL_FIELD_NAMES)
        assert set(TICK_FIELD_NAMES).issubset(set(TickRecord.__annotations__))

        pos_raw = serialize_record(POSITION_SCHEMA, POSITION_FIELD_NAMES, {"position_id": 1})
        pos_dict = dict(zip(POSITION_FIELD_NAMES, SeriesCodec.parse(pos_raw, POSITION_SCHEMA)))
        assert set(pos_dict.keys()) == set(PositionRecord.__annotations__)

        deal_raw = serialize_record(DEAL_SCHEMA, DEAL_FIELD_NAMES, {"deal": 2})
        deal_dict = dict(zip(DEAL_FIELD_NAMES, SeriesCodec.parse(deal_raw, DEAL_SCHEMA)))
        assert set(deal_dict.keys()) == set(DealRecord.__annotations__)

    def test_sensitive_dataclass_fields_redacted_in_repr(self) -> None:
        open_res = OpenAccountResult(
            code=0, login=123456, password="SecretMainPass!", investor_password="SecretInvPass!"
        )
        assert "SecretMainPass!" not in repr(open_res)
        assert "SecretInvPass!" not in repr(open_res)
        assert "123456" in repr(open_res)
        assert open_res.password == "SecretMainPass!"

        demo_req = DemoAccountRequest(
            first_name="Alice",
            second_name="Wonder",
            email="alice@secret.example",
            phone="+15551234567",
            zipcode="90210-secret",
            address="742 Evergreen Terrace",
            phone_password="PhoneSecret!",
            email_confirm_code=987654,
            phone_confirm_code=654321,
        )
        assert isinstance(demo_req, AccountOpeningRequest)
        demo_repr = repr(demo_req)
        for secret in (
            "Alice",
            "Wonder",
            "alice@secret.example",
            "+15551234567",
            "90210-secret",
            "742 Evergreen Terrace",
            "PhoneSecret!",
            "987654",
            "654321",
        ):
            assert secret not in demo_repr

        doc = AccountDocument(
            data_type=1,
            document_type=2,
            front_name="front_id.png",
            front_buffer=b"SENSITIVE_PASSPORT_BYTES",
            back_name="back_id.png",
            back_buffer=b"SENSITIVE_BACK_BYTES",
        )
        assert "SENSITIVE_PASSPORT_BYTES" not in repr(doc)
        assert "SENSITIVE_BACK_BYTES" not in repr(doc)

        real_req = RealAccountRequest(
            first_name="Bob",
            second_name="Builder",
            middle_name="MiddleSecret",
            birth_date_ms=631152000000,
            citizenship="SecretNation",
            tax_id="TAX-999-888-777",
            documents=[doc],
        )
        real_repr = repr(real_req)
        for secret in (
            "Bob",
            "Builder",
            "MiddleSecret",
            "631152000000",
            "SecretNation",
            "TAX-999-888-777",
            "front_id.png",
            "SENSITIVE_PASSPORT_BYTES",
        ):
            assert secret not in real_repr

    @pytest.mark.parametrize("bad_len", [-10, -1, 0])
    def test_helpers_nonpositive_lengths_return_empty_bytes(self, bad_len: int) -> None:
        assert truncate_ascii("EURUSD", bad_len) == b""
        assert pad_ascii("EURUSD", bad_len) == b""
        assert pad_bytes(b"EURUSD", bad_len) == b""

    def test_trading_float_or_default_helper_exists(self) -> None:
        assert _TradingMixin._float_or_default(0.0, 10.0) == 0.0
        assert _TradingMixin._float_or_default(None, 10.0) == 10.0


async def test_order_check_twice_raising_get_account_returns_minus99_dict(make_build_client) -> None:
    client = _make_client(make_build_client)
    client.symbol_info = AsyncMock(return_value=_symbol_info(trade_stops_level=0))
    client.symbol_info_tick = MagicMock(return_value={"ask": 1.1000, "bid": 1.0998})
    client.get_account = AsyncMock(side_effect=ProtocolError("account command 3 failed: code=1", code=1, command=3))
    res = await client.order_check(
        {"action": TRADE_ACTION_DEAL, "symbol": "EURUSD", "type": ORDER_TYPE_BUY, "volume": 0.1, "price": 1.1}
    )
    assert set(res) == {
        "retcode",
        "balance",
        "equity",
        "profit",
        "margin",
        "margin_free",
        "margin_level",
        "comment",
        "request",
    }
    assert res["retcode"] == -99
    assert res["balance"] == 0.0
    assert res["equity"] == 0.0
    assert res["profit"] == 0.0
    assert res["margin"] == 0.0
    assert res["margin_free"] == 0.0
    assert res["margin_level"] == 0.0
