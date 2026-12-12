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
from pymt5.constants import TRADE_RETCODE_DONE  # noqa: E402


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
