import struct
from unittest.mock import Mock

from conftest import build_cmd4_golden_body, build_cmd12_short_ack_body, build_cmd17_6380_body

from pymt5.transport import CommandResult


def test_make_build_client_sets_build_and_ready(make_build_client):
    client = make_build_client(server_build=6380, ready=True)
    assert client.transport.server_build == 6380
    assert client.transport.is_ready is True

    default_client = make_build_client()
    assert default_client.transport.server_build == 0
    assert default_client.transport.is_ready is False


def test_cmd4_golden_body_sentinels():
    body = build_cmd4_golden_body()
    assert len(body) == 708
    assert struct.unpack_from("<I", body, 0)[0] == 1  # pos_count
    # POSITION record at body offset 4 (absolute = 4 + record-relative).
    assert struct.unpack_from("<q", body, 4)[0] == 111000111
    assert struct.unpack_from("<q", body, 12)[0] == 222000222
    assert struct.unpack_from("<I", body, 20)[0] == 1700000001
    assert body[28:92].decode("utf-16-le").rstrip("\x00") == "XAUUSD"
    assert struct.unpack_from("<I", body, 92)[0] == 7
    assert struct.unpack_from("<d", body, 96)[0] == 3690.5
    assert struct.unpack_from("<d", body, 112)[0] == 3680.25
    assert struct.unpack_from("<d", body, 120)[0] == 3700.75
    assert struct.unpack_from("<Q", body, 128)[0] == 1000000
    assert struct.unpack_from("<d", body, 136)[0] == -12.5
    assert body[192:256].decode("utf-16-le").rstrip("\x00") == "pos6380"
    assert struct.unpack_from("<I", body, 264)[0] == 2
    assert struct.unpack_from("<i", body, 344)[0] == 123456789
    assert struct.unpack_from("<I", body, 348)[0] == 1  # ord_count
    # ORDER record at body offset 352 (absolute = 352 + record-relative).
    assert struct.unpack_from("<q", body, 352)[0] == 333000333
    assert body[360:424].decode("utf-16-le").rstrip("\x00") == "ord6380"
    assert body[424:488].decode("utf-16-le").rstrip("\x00") == "EURUSD"
    assert struct.unpack_from("<I", body, 500)[0] == 3
    assert struct.unpack_from("<d", body, 516)[0] == 3691.5
    assert struct.unpack_from("<d", body, 532)[0] == 3692.5
    assert struct.unpack_from("<q", body, 556)[0] == 2000000
    assert struct.unpack_from("<q", body, 564)[0] == 1000000
    assert struct.unpack_from("<I", body, 572)[0] == 4
    assert struct.unpack_from("<q", body, 584)[0] == 444000444
    assert body[592:656].decode("utf-16-le").rstrip("\x00") == "ordc6380"
    assert struct.unpack_from("<I", body, 664)[0] == 5


def test_cmd12_short_ack_body():
    body = build_cmd12_short_ack_body()
    assert len(body) == 4
    assert struct.unpack_from("<I", body, 0)[0] == 10009  # TRADE_RETCODE_DONE


def test_cmd17_6380_body():
    body = build_cmd17_6380_body()
    assert len(body) == 548
    assert struct.unpack_from("<I", body, 0)[0] == 42
    assert struct.unpack_from("<I", body, 274)[0] == 99
    assert not any(body[4:274])
    assert not any(body[278:])


def test_cmd17_6380_body_legacy_stride_misparse(make_build_client):
    client = make_build_client(server_build=6380)
    callback = Mock()
    handler = client.on_symbol_details(callback)
    result = CommandResult(command=17, code=0, body=build_cmd17_6380_body())
    handler(result)

    callback.assert_called_once()
    details = callback.call_args.args[0]
    assert len(details) == 2
    assert [d["symbol_id"] for d in details] == [42, 99]


def test_cmd12_short_ack_zero_ids(make_build_client):
    client = make_build_client(server_build=6380)
    body = build_cmd12_short_ack_body()
    tr = client._parse_trade_response(body, "XAUUSD", 0, 1000000)

    assert tr.success is True
    assert tr.deal == 0
    assert tr.order == 0
