"""Trade profile tests using the actual serialized command payload."""

import logging
import struct
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import mock_send

from pymt5 import TRADE_ACTION_MARKET_DEAL, MT5WebClient
from pymt5.constants import (
    CMD_TRADE_REQUEST,
    ORDER_FILLING_FOK,
    ORDER_FILLING_IOC,
    ORDER_FILLING_RETURN,
    ORDER_TYPE_BUY,
    ORDER_TYPE_BUY_LIMIT,
    ORDER_TYPE_SELL,
    ORDER_TYPE_SELL_LIMIT,
    POSITION_TYPE_BUY,
    TRADE_ACTION_DEAL,
    TRADE_ACTION_MODIFY,
    TRADE_ACTION_PENDING,
    TRADE_ACTION_REMOVE,
    TRADE_ACTION_SLTP,
    TRADE_RETCODE_INVALID_VOLUME,
    TRADE_RETCODE_NO_MONEY,
)
from pymt5.exceptions import ValidationError
from pymt5.transport import CommandResult, MT5WebSocketTransport


def make_client(profile: str = "legacy") -> MT5WebClient:
    client = MT5WebClient(trade_protocol=profile)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    return client


def payload_for(client: MT5WebClient) -> bytes:
    command, payload = client.transport.send_command.await_args.args
    assert command == CMD_TRADE_REQUEST
    return payload


@pytest.mark.parametrize(("profile", "size", "shift"), [("legacy", 236, 0), ("build_6090", 248, 12)])
async def test_trade_request_layout_and_fields(profile: str, size: int, shift: int) -> None:
    client = make_client(profile)
    await client.trade_request(
        action_id=1234,
        trade_action=TRADE_ACTION_MARKET_DEAL,
        symbol="EURUSD",
        volume=12_345_678,
        digits=5,
        type_flags=7,
        deviation=17,
        comment="trade-备注",
        position_id=0x1122334455667788,
        position_by=0x1020304050607080,
        time_expiration=1_700_000_000,
    )
    payload = payload_for(client)
    assert len(payload) == size
    assert struct.unpack_from("<II", payload) == (1234, TRADE_ACTION_MARKET_DEAL)
    assert struct.unpack_from("<Q", payload, 72)[0] == 12_345_678
    assert struct.unpack_from("<I", payload, 104)[0] == 7
    assert struct.unpack_from("<Q", payload, 144)[0] == 17
    if shift:
        assert payload[152:164] == b"\0" * 12
    comment = "trade-备注".encode("utf-16-le")
    assert payload[152 + shift : 216 + shift] == comment.ljust(64, b"\0")
    assert struct.unpack_from("<Q", payload, 216 + shift)[0] == 0x1122334455667788
    assert struct.unpack_from("<Q", payload, 224 + shift)[0] == 0x1020304050607080
    assert struct.unpack_from("<I", payload, 232 + shift)[0] == 1_700_000_000


@pytest.mark.parametrize(("profile", "size", "shift"), [("legacy", 236, 0), ("build_6090", 248, 12)])
@pytest.mark.parametrize("server_build", [6090, 6380])
@pytest.mark.parametrize("raw_action", [TRADE_ACTION_DEAL, TRADE_ACTION_MARKET_DEAL])
async def test_trade_request_explicit_profile_preserves_caller_action(
    profile: str, size: int, shift: int, server_build: int, raw_action: int
) -> None:
    client = make_client(profile)
    client.transport._server_build = server_build
    await client.trade_request(
        trade_action=raw_action,
        symbol="EURUSD",
        volume=1_000_000,
        comment="trade-备注",
    )
    payload = payload_for(client)
    assert len(payload) == size
    assert struct.unpack_from("<I", payload, 4)[0] == raw_action
    comment = "trade-备注".encode("utf-16-le")
    assert payload[152 + shift : 216 + shift] == comment.ljust(64, b"\0")


@pytest.mark.parametrize("server_build", [0, 6090, 6379, 6380, 6381])
@pytest.mark.parametrize("profile", ["auto", "legacy", "build_6090"])
async def test_auto_and_explicit_buy_market_wire_by_build(profile: str, server_build: int, make_build_client) -> None:
    if profile == "auto":
        client = make_build_client(server_build=server_build)
        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b"")
        )
    else:
        client = make_client(profile)
        client.transport._server_build = server_build
    await client.buy_market("EURUSD", 0.01)
    payload = payload_for(client)
    if profile == "build_6090" or (profile == "auto" and server_build >= 6380):
        expected_action, expected_size = TRADE_ACTION_MARKET_DEAL, 248
    else:
        expected_action, expected_size = TRADE_ACTION_DEAL, 236
    assert len(payload) == expected_size
    assert struct.unpack_from("<I", payload, 4)[0] == expected_action


@pytest.mark.parametrize("server_build", [0, 6090, 6379, 6380, 6381])
@pytest.mark.parametrize("profile", ["auto", "legacy", "build_6090"])
async def test_auto_and_explicit_close_position_wire_by_build(
    profile: str, server_build: int, make_build_client
) -> None:
    if profile == "auto":
        client = make_build_client(server_build=server_build)
        client.transport.send_command = mock_send(
            return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b"")
        )
    else:
        client = make_client(profile)
        client.transport._server_build = server_build
    client.get_positions = AsyncMock(
        return_value=[
            {
                "position_id": 54321,
                "trade_symbol": "EURUSD",
                "trade_action": POSITION_TYPE_BUY,
                "trade_volume": 10_000_000,
            }
        ]
    )
    await client.close_position("EURUSD", 54321, 0.1, order_type=ORDER_TYPE_SELL)
    payload = payload_for(client)
    if profile == "build_6090" or (profile == "auto" and server_build >= 6380):
        expected_action, expected_size = TRADE_ACTION_MARKET_DEAL, 248
    else:
        expected_action, expected_size = TRADE_ACTION_DEAL, 236
    assert len(payload) == expected_size
    assert struct.unpack_from("<I", payload, 4)[0] == expected_action


async def test_auto_build_zero_warns_once_per_transport(make_build_client, caplog) -> None:
    client = make_build_client(server_build=0)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    with caplog.at_level(logging.WARNING, logger="pymt5.client"):
        await client.buy_market("EURUSD", 0.01)
        first = payload_for(client)
        await client.buy_market("EURUSD", 0.01)
        second = payload_for(client)
    for payload in (first, second):
        assert len(payload) == 236
        assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_DEAL
    warnings = [record for record in caplog.records if "using legacy trade layout" in record.getMessage()]
    assert len(warnings) == 1


async def test_auto_build_over_6380_warns_once_per_transport_and_build(make_build_client, caplog) -> None:
    client = make_build_client(server_build=6381)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    with caplog.at_level(logging.WARNING, logger="pymt5.client"):
        await client.buy_market("EURUSD", 0.01)
        await client.buy_market("EURUSD", 0.01)
        payload = payload_for(client)
        assert len(payload) == 248
        assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_MARKET_DEAL
        warnings_6381 = [
            record
            for record in caplog.records
            if "unmodeled server_build 6381; using build_6090 trade layout" in record.getMessage()
        ]
        assert len(warnings_6381) == 1
        client.transport._server_build = 6382
        await client.buy_market("EURUSD", 0.01)
        await client.buy_market("EURUSD", 0.01)
        payload = payload_for(client)
        assert len(payload) == 248
        assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_MARKET_DEAL
        warnings_6382 = [
            record
            for record in caplog.records
            if "unmodeled server_build 6382; using build_6090 trade layout" in record.getMessage()
        ]
        assert len(warnings_6382) == 1


async def test_auto_profile_re_resolves_after_transport_replacement(make_build_client) -> None:
    client = make_build_client(server_build=6090)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    await client.buy_market("EURUSD", 0.01)
    payload = payload_for(client)
    assert len(payload) == 236
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_DEAL
    client.transport = MT5WebSocketTransport("ws://offline.invalid")
    client.transport._server_build = 6380
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    await client.buy_market("EURUSD", 0.01)
    payload = payload_for(client)
    assert len(payload) == 248
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_MARKET_DEAL


async def test_auto_6380_explicit_deal_footgun_248_action_1(make_build_client) -> None:
    client = make_build_client(server_build=6380)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    await client.trade_request(
        trade_action=TRADE_ACTION_DEAL,
        symbol="EURUSD",
        volume=1_000_000,
    )
    payload = payload_for(client)
    assert len(payload) == 248
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_DEAL


async def test_auto_non_int_server_build_falls_back_to_legacy(make_build_client, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="pymt5.client"):
        for raw in {MagicMock(), True, False}:
            caplog.clear()
            client = make_build_client()
            client.transport = MagicMock()
            client.transport.server_build = raw
            client.transport.send_command = mock_send(
                return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b"")
            )
            await client.buy_market("EURUSD", 0.01)
            first = payload_for(client)
            await client.buy_market("EURUSD", 0.01)
            second = payload_for(client)
            for payload in (first, second):
                assert len(payload) == 236
                assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_DEAL
            warnings = [
                record
                for record in caplog.records
                if "unmodeled server_build 0; using legacy trade layout" in record.getMessage()
            ]
            assert len(warnings) == (0 if raw is True else 1)


async def test_auto_default_is_legacy_at_build_6090_boundary() -> None:
    client = MT5WebClient()
    client.transport._server_build = 6090
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    await client.buy_market("EURUSD", 0.01)
    payload = payload_for(client)
    assert len(payload) == 236
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_DEAL


@pytest.mark.parametrize("invalid", ["", "6090", "BUILD_6090", None])
def test_invalid_profile_rejected(invalid: str | None) -> None:
    with pytest.raises(ValueError, match="trade_protocol"):
        MT5WebClient(trade_protocol=invalid)


@pytest.mark.parametrize(("profile", "action", "shift"), [("legacy", 1, 0), ("build_6090", 3, 12)])
@pytest.mark.parametrize(("method", "side"), [("buy_market", ORDER_TYPE_BUY), ("sell_market", ORDER_TYPE_SELL)])
async def test_market_helpers_use_profile(profile: str, action: int, shift: int, method: str, side: int) -> None:
    client = make_client(profile)
    await getattr(client, method)("EURUSD", 0.01, comment="test")
    payload = payload_for(client)
    assert len(payload) == 236 + shift
    assert struct.unpack_from("<I", payload, 4)[0] == action
    assert struct.unpack_from("<I", payload, 92)[0] == side
    assert struct.unpack_from("<I", payload, 0)[0] == 0
    assert struct.unpack_from("<I", payload, 104)[0] == 0


@pytest.mark.parametrize(("profile", "action", "shift"), [("legacy", 1, 0), ("build_6090", 3, 12)])
async def test_close_and_other_actions(profile: str, action: int, shift: int) -> None:
    client = make_client(profile)
    client.get_positions = AsyncMock(
        return_value=[
            {
                "position_id": 54321,
                "trade_symbol": "EURUSD",
                "trade_action": POSITION_TYPE_BUY,
                "trade_volume": 10_000_000,
            }
        ]
    )
    await client.close_position("EURUSD", 54321, 0.1, order_type=ORDER_TYPE_SELL)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == action
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_SELL
    assert struct.unpack_from("<Q", payload, 216 + shift)[0] == 54321
    await client.buy_limit("EURUSD", 0.1, 1.1)
    assert struct.unpack_from("<I", payload_for(client), 4)[0] == TRADE_ACTION_PENDING
    client.get_orders = AsyncMock(
        return_value=[
            {
                "trade_order": 1234,
                "trade_symbol": "EURUSD",
                "order_type": ORDER_TYPE_BUY_LIMIT,
                "type_filling": ORDER_FILLING_RETURN,
                "volume_current": 1000000,
                "digits": 2,
            }
        ]
    )
    await client.cancel_pending_order(1234)
    assert struct.unpack_from("<I", payload_for(client), 4)[0] == TRADE_ACTION_REMOVE
    await client.modify_pending_order("EURUSD", 1234, 1.1)
    assert struct.unpack_from("<I", payload_for(client), 4)[0] == TRADE_ACTION_MODIFY
    await client.modify_position_sltp("EURUSD", 54321, sl=1.0)
    assert struct.unpack_from("<I", payload_for(client), 4)[0] == TRADE_ACTION_SLTP


@pytest.mark.parametrize(
    ("profile", "action"), [("legacy", TRADE_ACTION_DEAL), ("build_6090", TRADE_ACTION_MARKET_DEAL)]
)
async def test_close_position_uses_opposite_side_on_matching_symbol(profile: str, action: int) -> None:
    client = make_client(profile)
    client.get_positions = AsyncMock(
        return_value=[{"position_id": 1234, "trade_symbol": "EURUSD", "trade_action": 1, "trade_volume": 10_000_000}]
    )
    await client.close_position("EURUSD", 1234, 0.1)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == action
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
@pytest.mark.parametrize("method", ["buy_market", "sell_market", "close_position"])
async def test_market_helpers_preserve_action_id_and_flags(profile: str, method: str) -> None:
    client = make_client(profile)
    if method == "close_position":
        client.get_positions = AsyncMock(
            return_value=[
                {
                    "position_id": 1234,
                    "trade_symbol": "EURUSD",
                    "trade_action": POSITION_TYPE_BUY,
                    "trade_volume": 10_000_000,
                }
            ]
        )
        await client.close_position("EURUSD", 1234, 0.1, order_type=ORDER_TYPE_SELL, action_id=1001, type_flags=2)
    else:
        await getattr(client, method)("EURUSD", 0.1, action_id=1001, type_flags=2)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 0)[0] == 1001
    assert struct.unpack_from("<I", payload, 104)[0] == 2


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
@pytest.mark.parametrize("position_id", [0, -1])
async def test_close_position_rejects_invalid_id_without_sending(profile: str, position_id: int) -> None:
    client = make_client(profile)
    client.get_positions = AsyncMock()
    with pytest.raises(ValueError, match="position_id must be > 0"):
        await client.close_position("EURUSD", position_id, 0.1)
    client.get_positions.assert_not_awaited()
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
@pytest.mark.parametrize(
    ("positions", "failure"),
    [
        ([], None),
        ([{"position_id": 1234, "trade_symbol": "EURUSD"}], None),
        ([{"position_id": 1234, "trade_symbol": "EURUSD", "trade_action": 17}], None),
        (None, RuntimeError("position query failed")),
    ],
)
async def test_close_position_fails_safely_if_direction_unknown(profile: str, positions, failure) -> None:
    client = make_client(profile)
    client.get_positions = AsyncMock(return_value=positions, side_effect=failure)
    with pytest.raises(ValueError):
        await client.close_position("EURUSD", 1234, 0.1)
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
@pytest.mark.parametrize("position_symbol", [None, "", "GBPUSD"])
async def test_close_position_rejects_missing_or_mismatched_symbol(profile: str, position_symbol: str | None) -> None:
    client = make_client(profile)
    position = {"position_id": 1234, "trade_action": 1}
    if position_symbol is not None:
        position["trade_symbol"] = position_symbol
    client.get_positions = AsyncMock(return_value=[position])
    with pytest.raises(ValueError, match="symbol mismatch"):
        await client.close_position("EURUSD", 1234, 0.1)
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("failure_mode", ["not-found", "symbol-mismatch", "query-failure"])
async def test_close_position_explicit_type_fails_safely(failure_mode: str) -> None:
    client = make_client()
    if failure_mode == "not-found":
        client.get_positions = AsyncMock(return_value=[])
    elif failure_mode == "symbol-mismatch":
        client.get_positions = AsyncMock(
            return_value=[
                {
                    "position_id": 1234,
                    "trade_symbol": "GBPUSD",
                    "trade_action": POSITION_TYPE_BUY,
                    "trade_volume": 10_000_000,
                }
            ]
        )
    else:
        client.get_positions = AsyncMock(side_effect=RuntimeError("position query failed"))
    with pytest.raises(ValidationError):
        await client.close_position("EURUSD", 1234, 0.1, order_type=ORDER_TYPE_SELL)
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("case", ["missing", "none", "zero"])
async def test_close_position_missing_or_zero_trade_volume_fails_closed(case: str) -> None:
    client = make_client()
    position = {"position_id": 1234, "trade_symbol": "EURUSD", "trade_action": POSITION_TYPE_BUY}
    if case == "none":
        position["trade_volume"] = None
    elif case == "zero":
        position["trade_volume"] = 0
    client.get_positions = AsyncMock(return_value=[position])
    with pytest.raises(ValidationError):
        await client.close_position("EURUSD", 1234, 0.1, order_type=ORDER_TYPE_SELL)
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
@pytest.mark.parametrize("action", [TRADE_ACTION_DEAL, TRADE_ACTION_MARKET_DEAL])
async def test_order_send_preserves_explicit_action_and_flags(profile: str, action: int) -> None:
    client = make_client(profile)
    await client.order_send(
        {"action": action, "symbol": "EURUSD", "volume": 0.1, "type": ORDER_TYPE_BUY, "action_id": 42, "type_flags": 9}
    )
    payload = payload_for(client)
    assert struct.unpack_from("<II", payload) == (42, action)
    assert struct.unpack_from("<I", payload, 104)[0] == 9


@pytest.mark.parametrize("profile", ["legacy", "build_6090"])
async def test_market_action_requires_positive_volume(profile: str) -> None:
    client = make_client(profile)
    with pytest.raises(ValueError, match="volume must be > 0"):
        await client.trade_request(trade_action=TRADE_ACTION_MARKET_DEAL, volume=0)
    with pytest.raises(ValueError):
        await client.buy_market("EURUSD", 0)
    client.transport.send_command.assert_not_awaited()


@pytest.mark.parametrize("action", [TRADE_ACTION_DEAL, TRADE_ACTION_MARKET_DEAL])
@pytest.mark.parametrize(
    ("volume", "margin", "retcode"),
    [(0.1, 100.0, 0), (0.005, 100.0, TRADE_RETCODE_INVALID_VOLUME), (0.1, 1000.0, TRADE_RETCODE_NO_MONEY)],
)
async def test_order_check_market_action_validation_and_margin(action: int, volume: float, margin: float, retcode: int):
    client = make_client("build_6090")
    client.symbol_info = AsyncMock(
        return_value={
            "trade_mode": 4,
            "volume_min": 0.01,
            "volume_max": 100.0,
            "volume_step": 0.01,
            "point": 0.0001,
        }
    )
    client.get_account = AsyncMock(return_value={"balance": 1000.0, "equity": 1000.0, "margin": 50.0})
    client.order_calc_margin = AsyncMock(return_value=margin)
    result = await client.order_check(
        {"action": action, "symbol": "EURUSD", "volume": volume, "type": ORDER_TYPE_BUY, "price": 1.1}
    )
    assert result["retcode"] == retcode
    if retcode == TRADE_RETCODE_INVALID_VOLUME:
        client.order_calc_margin.assert_not_awaited()
    else:
        client.order_calc_margin.assert_awaited_once_with(ORDER_TYPE_BUY, "EURUSD", volume, 1.1)
        assert result["margin"] == pytest.approx(50.0 + margin)


async def test_buy_limit_default_payload_filling_at_96() -> None:
    # Step 3: decoded flags=3 ({FOK, RETURN}) default resolves to RETURN(2)
    # at offset 96.
    client = make_client()
    client._full_symbols["EURUSD"] = {"filling_mode": 3}
    await client.buy_limit("EURUSD", 0.01, 1.1)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_PENDING
    assert struct.unpack_from("<I", payload, 80)[0] == 5
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_RETURN


async def test_buy_limit_explicit_fok_payload_at_96() -> None:
    # Explicit filling=0 always wins over the decoded supported set.
    client = make_client()
    client._full_symbols["EURUSD"] = {"filling_mode": 3}
    await client.buy_limit("EURUSD", 0.01, 1.1, filling=ORDER_FILLING_FOK)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 80)[0] == 5
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_FOK


async def test_pending_payload_fok_only_symbol_sends_return_at_96() -> None:
    # Plan 024: FOK-only filling_mode=1 (e.g. BTCUSD) still sends RETURN(2) at offset 96.
    client = make_client()
    client._full_symbols["BTCUSD"] = {"filling_mode": 1}
    await client.buy_limit("BTCUSD", 0.01, 45000.0)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_PENDING
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_RETURN


async def test_cancel_pending_order_payload_complete_offsets() -> None:
    # Step 4: REMOVE carries symbol/digits/trade_type/filling/volume resolved
    # from the live get_orders() record (volume_current unrescaled).
    client = make_client()
    client.get_orders = AsyncMock(
        return_value=[
            {
                "trade_order": 1234,
                "trade_symbol": "EURUSD",
                "order_type": ORDER_TYPE_BUY_LIMIT,
                "type_filling": ORDER_FILLING_RETURN,
                "volume_current": 1000000,
                "digits": 2,
            }
        ]
    )
    await client.cancel_pending_order(1234)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_REMOVE
    assert payload[8:72] == "EURUSD".encode("utf-16-le").ljust(64, b"\0")
    assert struct.unpack_from("<Q", payload, 72)[0] == 1000000
    assert struct.unpack_from("<I", payload, 80)[0] == 2
    assert struct.unpack_from("<Q", payload, 84)[0] == 1234
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_RETURN
    client.get_orders.assert_awaited_once()


async def test_modify_pending_order_payload_complete_offsets() -> None:
    # Step 4: MODIFY carries digits/trade_type/filling/volume resolved from
    # the live get_orders() record (volume_current unrescaled).
    client = make_client()
    client.get_orders = AsyncMock(
        return_value=[
            {
                "trade_order": 1234,
                "trade_symbol": "EURUSD",
                "order_type": ORDER_TYPE_SELL_LIMIT,
                "type_filling": ORDER_FILLING_IOC,
                "volume_current": 7654321,
                "digits": 3,
            }
        ]
    )
    await client.modify_pending_order("EURUSD", 1234, 1.1)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_MODIFY
    assert struct.unpack_from("<Q", payload, 72)[0] == 7654321
    assert struct.unpack_from("<I", payload, 80)[0] == 3
    assert struct.unpack_from("<Q", payload, 84)[0] == 1234
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_SELL_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_IOC
    assert struct.unpack_from("<d", payload, 112)[0] == pytest.approx(1.1)
    client.get_orders.assert_awaited_once()


async def test_modify_pending_order_payload_preserves_live_sl_tp_when_omitted() -> None:
    client = make_client()
    client.get_orders = AsyncMock(
        return_value=[
            {
                "trade_order": 1234,
                "trade_symbol": "BTCUSD",
                "order_type": ORDER_TYPE_BUY_LIMIT,
                "type_filling": ORDER_FILLING_RETURN,
                "volume_current": 1000000,
                "digits": 0,
                "price_sl": 45000.0,
                "price_tp": 50000.0,
                "type_time": 2,
                "time_expiration": 1700000000,
            }
        ]
    )
    await client.modify_pending_order("BTCUSD", 1234, 46000.0)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_MODIFY
    assert struct.unpack_from("<I", payload, 100)[0] == 2
    assert struct.unpack_from("<d", payload, 112)[0] == pytest.approx(46000.0)
    assert struct.unpack_from("<d", payload, 128)[0] == pytest.approx(45000.0)
    assert struct.unpack_from("<d", payload, 136)[0] == pytest.approx(50000.0)
    assert struct.unpack_from("<I", payload, 232)[0] == 1700000000


async def test_pending_payload_auto_6380_build_6090_reserve_248(make_build_client) -> None:
    # Plan 005 interaction: auto/build_6090 payload length 248 with the
    # 12-byte reserve; offsets 80/92/96 stay pre-reserve (profile-invariant).
    client = make_build_client(server_build=6380)
    client.transport.send_command = mock_send(return_value=CommandResult(command=CMD_TRADE_REQUEST, code=0, body=b""))
    client._full_symbols["EURUSD"] = {"filling_mode": 3}
    await client.buy_limit("EURUSD", 0.01, 1.1)
    payload = payload_for(client)
    assert len(payload) == 248
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_PENDING
    assert struct.unpack_from("<I", payload, 80)[0] == 5
    assert struct.unpack_from("<I", payload, 92)[0] == ORDER_TYPE_BUY_LIMIT
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_RETURN
    assert payload[152:164] == b"\0" * 12


@pytest.mark.parametrize("method", ["buy_market", "sell_market", "close_position", "close_position_by"])
async def test_market_helpers_payload_filling_fok_at_96(method: str) -> None:
    client = make_client()
    if method in ("buy_market", "sell_market"):
        await getattr(client, method)("EURUSD", 0.01)
    elif method == "close_position":
        client.get_positions = AsyncMock(
            return_value=[
                {
                    "position_id": 54321,
                    "trade_symbol": "EURUSD",
                    "trade_action": POSITION_TYPE_BUY,
                    "trade_volume": 10_000_000,
                }
            ]
        )
        await client.close_position("EURUSD", 54321, 0.1, order_type=ORDER_TYPE_SELL)
    else:
        await client.close_position_by("EURUSD", 54321, 54322)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 96)[0] == ORDER_FILLING_FOK


async def test_modify_position_sltp_payload_characterization_unchanged() -> None:
    # Characterization: SLTP wire shape pinned unchanged (digits@80=0,
    # trade_type@92=0, type_filling@96=0). The 2026-12-11 demo proved this
    # helper changed sl/tp exactly on 6380, so do not "fix" it blindly.
    client = make_client()
    await client.modify_position_sltp("EURUSD", 54321, sl=1.0, tp=1.2)
    payload = payload_for(client)
    assert struct.unpack_from("<I", payload, 4)[0] == TRADE_ACTION_SLTP
    assert struct.unpack_from("<I", payload, 80)[0] == 0
    assert struct.unpack_from("<I", payload, 92)[0] == 0
    assert struct.unpack_from("<I", payload, 96)[0] == 0
    assert struct.unpack_from("<Q", payload, 216)[0] == 54321
    assert struct.unpack_from("<d", payload, 128)[0] == pytest.approx(1.0)
    assert struct.unpack_from("<d", payload, 136)[0] == pytest.approx(1.2)
