import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import struct  # noqa: E402

import pytest  # noqa: E402

from pymt5.client import MT5WebClient  # noqa: E402
from pymt5.constants import (  # noqa: E402
    DEFAULT_TOKEN_LENGTH,
    PROP_F32,
    PROP_F64,
    PROP_FIXED_STRING,
    PROP_I32,
    PROP_I64,
    PROP_U16,
    PROP_U32,
    TRADE_RETCODE_DONE,
)
from pymt5.protocol import SeriesCodec, pack_outer  # noqa: E402
from pymt5.schemas import ACCOUNT_WEB_MAIN_SCHEMA  # noqa: E402


@pytest.fixture
def make_build_client():
    def _make(server_build: int = 0, *, ready: bool = False) -> MT5WebClient:
        client = MT5WebClient()
        client.transport._server_build = server_build
        if ready:
            client.transport.is_ready = True
        return client

    return _make


# Length of the retcode-only short ack body for cmd=12. The observed 6380
# short ack is retcode-only, as mirrored at tests/test_client_features.py:438-441.
CMD12_SHORT_ACK_LEN = 4


def build_cmd4_golden_body() -> bytes:
    # Counted body: U32 pos_count + POSITION record (344 B) + U32 ord_count
    # + ORDER record (356 B) = 708 B. Offsets below are record-relative
    # offsets derived from POSITION_SCHEMA (pymt5/schemas.py:81-108) and
    # ORDER_SCHEMA (pymt5/schemas.py:142-173), hard-coded here so this
    # builder stays independent of the schemas under test.
    body = bytearray(708)
    struct.pack_into("<I", body, 0, 1)  # pos_count
    pos = 4  # POSITION record start (body offset 4)
    struct.pack_into("<q", body, pos + 0, 111000111)  # position_id @0
    struct.pack_into("<q", body, pos + 8, 222000222)  # trade_order @8
    struct.pack_into("<I", body, pos + 16, 1700000001)  # time_create @16
    body[pos + 24 : pos + 24 + 64] = "XAUUSD".encode("utf-16-le").ljust(64, b"\x00")  # trade_symbol @24
    struct.pack_into("<I", body, pos + 88, 7)  # trade_action @88
    struct.pack_into("<d", body, pos + 92, 3690.5)  # price_open @92
    struct.pack_into("<d", body, pos + 108, 3680.25)  # sl @108
    struct.pack_into("<d", body, pos + 116, 3700.75)  # tp @116
    struct.pack_into("<Q", body, pos + 124, 1000000)  # trade_volume @124
    struct.pack_into("<d", body, pos + 132, -12.5)  # profit @132
    body[pos + 188 : pos + 188 + 64] = "pos6380".encode("utf-16-le").ljust(64, b"\x00")  # comment @188
    struct.pack_into("<I", body, pos + 260, 2)  # digits @260
    struct.pack_into("<i", body, pos + 340, 123456789)  # time_update_ms @340
    struct.pack_into("<I", body, 348, 1)  # ord_count at body offset 348
    order = 352  # ORDER record start (body offset 352)
    struct.pack_into("<q", body, order + 0, 333000333)  # trade_order @0
    body[order + 8 : order + 8 + 64] = "ord6380".encode("utf-16-le").ljust(64, b"\x00")  # order_id @8
    body[order + 72 : order + 72 + 64] = "EURUSD".encode("utf-16-le").ljust(64, b"\x00")  # trade_symbol @72
    struct.pack_into("<I", body, order + 148, 3)  # order_type @148
    struct.pack_into("<d", body, order + 164, 3691.5)  # price_order @164
    struct.pack_into("<d", body, order + 180, 3692.5)  # price_current @180
    struct.pack_into("<q", body, order + 204, 2000000)  # volume_initial @204
    struct.pack_into("<q", body, order + 212, 1000000)  # volume_current @212
    struct.pack_into("<I", body, order + 220, 4)  # order_state @220
    struct.pack_into("<q", body, order + 232, 444000444)  # position_id @232
    body[order + 240 : order + 240 + 64] = "ordc6380".encode("utf-16-le").ljust(64, b"\x00")  # comment @240
    struct.pack_into("<I", body, order + 312, 5)  # digits @312
    return bytes(body)


def build_cmd12_short_ack_body() -> bytes:
    # Retcode-only short ack (CMD12_SHORT_ACK_LEN bytes, no trailing fields),
    # mirroring the demo capture at tests/test_client_features.py:438-441.
    return struct.pack("<I", TRADE_RETCODE_DONE)


def build_cmd17_6380_body() -> bytes:
    # Two 274-byte records (548 B total); only symbol_id at offset 0 of each
    # record is placed, all other bytes zero. 6380 cmd=17 field semantics
    # beyond record size and symbol_id at offset 0 are unverified.
    record0 = bytearray(274)
    struct.pack_into("<I", record0, 0, 42)
    record1 = bytearray(274)
    struct.pack_into("<I", record1, 0, 99)
    return bytes(record0 + record1)


class FakeWebSocket:
    """Shared fake WebSocket (plan 022).

    ``messages=None`` selects queue-backed mode exposing ``.messages``
    (``asyncio.Queue``) and ``.reading`` (``asyncio.Event`` set when
    ``__anext__`` starts waiting); ``None`` item -> EOF, ``Exception``
    item -> raise.  A list ``messages`` yields items in order; when
    exhausted it blocks forever with ``block_when_empty=True`` or raises
    ``StopAsyncIteration`` immediately otherwise.
    """

    def __init__(self, messages=None, *, block_when_empty=False):
        self._block_when_empty = block_when_empty
        self.send = AsyncMock()
        self.close = AsyncMock()
        self._index = 0
        if messages is None:
            self.messages = asyncio.Queue()
            self.reading = asyncio.Event()
            self._messages = None
        else:
            self._messages = list(messages)

    def __aiter__(self):
        if self._messages is not None:
            self._index = 0
        return self

    async def __anext__(self):
        if self._messages is None:
            self.reading.set()
            item = await self.messages.get()
            if item is None:
                raise StopAsyncIteration
            if isinstance(item, Exception):
                raise item
            return item
        if self._index < len(self._messages):
            item = self._messages[self._index]
            self._index += 1
            return item
        if self._block_when_empty:
            await asyncio.Event().wait()
        raise StopAsyncIteration

    async def recv(self):
        return await self.__anext__()


def mock_send(*, return_value=None, side_effect=None) -> AsyncMock:
    """Return an AsyncMock for ``client.transport.send_command``.

    Only non-None kwargs are passed through, so bare ``mock_send()``
    keeps bare ``AsyncMock()`` semantics.
    """
    kwargs = {}
    if return_value is not None:
        kwargs["return_value"] = return_value
    if side_effect is not None:
        kwargs["side_effect"] = side_effect
    return AsyncMock(**kwargs)


def serialize_record(schema, field_names, values, *, string_default="") -> bytes:
    """Serialize one named record; omitted fixed-strings use ``string_default``."""
    fields = []
    for field_spec, name in zip(schema, field_names):
        entry = dict(field_spec)
        prop_type = entry["propType"]
        if name in values:
            entry["propValue"] = values[name]
        elif prop_type == PROP_FIXED_STRING:
            entry["propValue"] = string_default
        elif prop_type in (PROP_F32, PROP_F64):
            entry["propValue"] = 0.0
        else:
            entry["propValue"] = 0
        fields.append(entry)
    return SeriesCodec.serialize(fields)


def make_login_body() -> bytes:
    """Build a minimal valid login response body (160 token + 8 session)."""
    return bytes(160) + (42).to_bytes(8, "little", signed=False)


def make_bootstrap_response_body(code=0, token=None, key=None, prefix=None) -> bytes:
    """Build a valid (or invalid) bootstrap response body."""
    pfx = prefix or bytes(2)
    tok = token or (b"\xab" * DEFAULT_TOKEN_LENGTH)
    k = key or (b"\xcd" * 16)
    return pfx + tok + k


def build_encrypted_response(cipher, command, code, body) -> bytes:
    """Encrypt a response frame the same way the server would."""
    inner = b"\x00\x00" + struct.pack("<H", command) + bytes([code]) + body
    encrypted = cipher.encrypt(inner)
    return pack_outer(encrypted)


def build_tick_body(
    symbol_id=1,
    tick_time=1700000000,
    fields=0,
    bid=1.1000,
    ask=1.1002,
    last=0.0,
    tick_volume=10,
    time_ms_delta=500,
    flags=0,
) -> bytes:
    """Serialize a single tick record into binary bytes."""
    field_specs = [
        {"propType": PROP_U32, "propValue": symbol_id},
        {"propType": PROP_I32, "propValue": tick_time},
        {"propType": PROP_U32, "propValue": fields},
        {"propType": PROP_F64, "propValue": bid},
        {"propType": PROP_F64, "propValue": ask},
        {"propType": PROP_F64, "propValue": last},
        {"propType": PROP_I64, "propValue": tick_volume},
        {"propType": PROP_U32, "propValue": time_ms_delta},
        {"propType": PROP_U16, "propValue": flags},
    ]
    return SeriesCodec.serialize(field_specs)


def build_book_body(
    symbol_id=42,
    bid_count=1,
    ask_count=1,
    bid_price=1.10,
    bid_volume=100,
    ask_price=1.11,
    ask_volume=200,
) -> bytes:
    """Build a book push body with count header, book header, and levels."""
    count_header = struct.pack("<I", 1)
    header_fields = [
        {"propType": PROP_U32, "propValue": symbol_id},
        {"propType": PROP_I32, "propValue": 0},
        {"propType": PROP_I32, "propValue": 0},
        {"propType": PROP_U32, "propValue": bid_count},
        {"propType": PROP_U32, "propValue": ask_count},
        {"propType": PROP_U16, "propValue": 0},
    ]
    header_data = SeriesCodec.serialize(header_fields)
    bid_level = SeriesCodec.serialize(
        [
            {"propType": PROP_F64, "propValue": bid_price},
            {"propType": PROP_I64, "propValue": bid_volume},
        ]
    )
    ask_level = SeriesCodec.serialize(
        [
            {"propType": PROP_F64, "propValue": ask_price},
            {"propType": PROP_I64, "propValue": ask_volume},
        ]
    )
    return count_header + header_data + bid_level + ask_level


def build_account_body() -> bytes:
    """Build a minimal valid account response body."""
    schema_with_values = []
    for field in ACCOUNT_WEB_MAIN_SCHEMA:
        entry = dict(field)
        entry["propValue"] = 0.0 if field["propType"] == PROP_F64 else 0
        schema_with_values.append(entry)
    return SeriesCodec.serialize(schema_with_values)
