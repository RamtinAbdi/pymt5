"""Order lifecycle manager for tracking order states and positions."""

from __future__ import annotations

import enum
import math
import warnings
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from pymt5._logging import get_logger
from pymt5.constants import (
    TRADE_RETCODE_CANCEL,
    TRADE_RETCODE_DONE,
    TRADE_RETCODE_DONE_PARTIAL,
    TRADE_RETCODE_PLACED,
    TRADE_RETCODE_REJECT,
)
from pymt5.types import Record, TradeResult

logger = get_logger("pymt5.order_manager")


class OrderState(enum.Enum):
    """Possible states of a tracked order."""

    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"
    EXPIRED = "expired"


_TERMINAL_STATES: frozenset[OrderState] = frozenset(
    {
        OrderState.FILLED,
        OrderState.CANCELED,
        OrderState.REJECTED,
        OrderState.EXPIRED,
    }
)

_PUSH_STATE_MAP: dict[int, OrderState] = {
    0: OrderState.PENDING,  # ORDER_STATE_STARTED
    1: OrderState.PENDING,  # ORDER_STATE_PLACED
    2: OrderState.CANCELED,  # ORDER_STATE_CANCELED
    3: OrderState.PARTIALLY_FILLED,  # ORDER_STATE_PARTIAL
    4: OrderState.FILLED,  # ORDER_STATE_FILLED
    5: OrderState.REJECTED,  # ORDER_STATE_REJECTED
    6: OrderState.EXPIRED,  # ORDER_STATE_EXPIRED
}


def _coerce_finite_float(value: Any) -> float | None:
    """Convert *value* to a finite float, returning ``None`` for invalid/non-finite inputs."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _resolve_push_volume(raw_current: Any, raw_initial: Any, order_volume: float) -> float | None:
    """Parse and clamp remaining volume from a push record into ``[0.0, order_volume]``."""
    current_vol = _coerce_finite_float(raw_current)
    if current_vol is None:
        return None
    initial_vol = _coerce_finite_float(raw_initial)
    if (
        initial_vol is not None
        and initial_vol > 0.0
        and order_volume > 0.0
        and isinstance(raw_initial, int)
        and initial_vol / order_volume >= 1000.0
    ):
        current_vol *= order_volume / initial_vol
    return min(max(current_vol, 0.0), max(order_volume, 0.0))


@dataclass
class TrackedOrder:
    """Snapshot of a tracked order with its current state."""

    order_id: int
    symbol: str
    order_type: int
    volume: float
    price: float
    state: OrderState = OrderState.PENDING
    filled_volume: float = 0.0
    fill_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    comment: str = ""
    raw: Record = field(default_factory=dict)


@dataclass
class PositionSummary:
    """Aggregated position summary for a symbol."""

    symbol: str
    net_volume: float  # positive=long, negative=short
    avg_price: float
    unrealized_pnl: float = 0.0
    order_count: int = 0


class OrderManager:
    """Track order lifecycle state in an in-memory registry.

    The manager can be fed data from trade results and push notifications to
    keep tracked orders up to date. Events for untracked nonzero ids are
    buffered in one global FIFO deque (``maxlen=256``) and replayed on
    :meth:`track_order`; entries for ids that are never tracked expire only
    by that FIFO bound (the oldest entry is evicted on overflow). It does
    not populate position summaries; use
    :meth:`MT5WebClient.get_positions` for authoritative positions.
    """

    def __init__(self) -> None:
        """Initialize empty order and position registries."""
        self._orders: dict[int, TrackedOrder] = {}
        self._positions: dict[str, PositionSummary] = {}
        self._state_change_callbacks: list[Callable[[TrackedOrder, OrderState], Any]] = []
        self._event_buffer: deque[tuple[int, str, Mapping[str, Any]]] = deque(maxlen=256)
        self._replaying: bool = False

    # -- Order tracking --

    def track_order(
        self,
        order_id: int,
        symbol: str,
        order_type: int,
        volume: float,
        price: float,
        **kwargs: Any,
    ) -> TrackedOrder:
        """Begin tracking a new order.

        If an order with the same *order_id* already exists, it is replaced,
        unless the existing order is terminal: then the existing object is
        mutated in place (descriptive fields overwritten, ``raw`` merged)
        preserving its terminal state and fill history.
        """
        existing = self._orders.get(order_id)
        if existing is not None and existing.state in _TERMINAL_STATES:
            order = existing
            order.symbol = symbol
            order.order_type = order_type
            order.volume = volume
            order.price = price
            order.sl = float(kwargs.get("sl", 0.0))
            order.tp = float(kwargs.get("tp", 0.0))
            order.comment = str(kwargs.get("comment", ""))
            order.raw.update(dict(kwargs.get("raw", {})))
        else:
            order = TrackedOrder(
                order_id=order_id,
                symbol=symbol,
                order_type=order_type,
                volume=volume,
                price=price,
                sl=float(kwargs.get("sl", 0.0)),
                tp=float(kwargs.get("tp", 0.0)),
                comment=str(kwargs.get("comment", "")),
                raw=dict(kwargs.get("raw", {})),
            )
            self._orders[order_id] = order
        logger.debug("tracking order %d %s vol=%.4f price=%.5f", order_id, symbol, volume, price)
        if self._replaying:
            return order
        self._replaying = True
        try:
            for entry in list(self._event_buffer):
                entry_id, kind, payload = entry
                if entry_id != order_id:
                    continue
                try:
                    self._event_buffer.remove(entry)
                except ValueError:
                    pass
                if kind == "trade_result":
                    self._apply_trade_result(order, payload)
                else:
                    self._apply_push(order, payload)
        finally:
            self._replaying = False
        return order

    def update_from_trade_result(self, trade_result: TradeResult | Mapping[str, Any]) -> TrackedOrder | None:
        """Update a tracked order from a :class:`TradeResult` or mapping record.

        Expected fields: ``order`` (or ``trade_order``), ``retcode``, and
        optionally ``deal``, ``volume``, ``price``, ``comment``.

        Returns the updated :class:`TrackedOrder` or ``None`` if the
        order is not being tracked.
        """
        result_data: dict[str, Any] = (
            asdict(trade_result) if isinstance(trade_result, TradeResult) else dict(trade_result)
        )
        raw_order_id = result_data.get("order")
        if not raw_order_id:
            raw_order_id = result_data.get("trade_order", 0)
        order_id = int(raw_order_id or 0)
        if not order_id:
            return None
        order = self._orders.get(order_id)
        if order is None:
            self._event_buffer.append((order_id, "trade_result", dict(result_data)))
            return None
        return self._apply_trade_result(order, result_data)

    def _apply_trade_result(self, order: TrackedOrder, result_data: Mapping[str, Any]) -> TrackedOrder:
        if order.state in _TERMINAL_STATES:
            return order

        retcode = result_data.get("retcode", 0)
        old_state = order.state

        # Map retcode to state
        if retcode == TRADE_RETCODE_DONE:
            order.state = OrderState.FILLED
            order.filled_volume = order.volume
        elif retcode == TRADE_RETCODE_DONE_PARTIAL:
            order.state = OrderState.PARTIALLY_FILLED
            raw_volume = result_data.get("volume", 0)
            filled = _coerce_finite_float(raw_volume)
            if filled is not None and filled > 0.0:
                if isinstance(raw_volume, int) and order.volume > 0.0 and filled > order.volume and filled >= 10_000.0:
                    filled /= 10**8
                order.filled_volume = max(order.filled_volume, min(filled, max(order.volume, 0.0)))
        elif retcode == TRADE_RETCODE_REJECT:
            order.state = OrderState.REJECTED
        elif retcode == TRADE_RETCODE_CANCEL:
            order.state = OrderState.CANCELED
        elif retcode == TRADE_RETCODE_PLACED:
            order.state = OrderState.PENDING

        fill_price = _coerce_finite_float(result_data.get("price"))
        if fill_price is not None and fill_price > 0.0:
            order.fill_price = fill_price
        if "comment" in result_data:
            order.comment = str(result_data["comment"])

        order.raw.update(result_data)

        if order.state != old_state:
            self._fire_state_change(order, old_state)

        return order

    def update_from_push(self, push_data: Mapping[str, Any]) -> None:
        """Update tracked orders from a push notification.

        Handles order-state pushes that contain ``order`` or ``trade_order``,
        ``state`` or ``order_state``, and optionally ``volume_current``.
        """
        raw_order_id = push_data.get("order")
        if not raw_order_id:
            raw_order_id = push_data.get("trade_order", 0)
        order_id = int(raw_order_id or 0)
        if not order_id:
            return
        order = self._orders.get(order_id)
        if order is None:
            self._event_buffer.append((order_id, "push", dict(push_data)))
            return
        self._apply_push(order, push_data)

    def _apply_push(self, order: TrackedOrder, push_data: Mapping[str, Any]) -> None:
        if order.state in _TERMINAL_STATES:
            return

        old_state = order.state
        state_val = push_data.get("state", push_data.get("order_state"))

        if state_val is not None:
            new_state = _PUSH_STATE_MAP.get(state_val)
            if new_state is not None:
                order.state = new_state

        current_vol = (
            _resolve_push_volume(push_data.get("volume_current"), push_data.get("volume_initial"), order.volume)
            if "volume_current" in push_data
            else None
        )
        if current_vol is not None:
            order.filled_volume = max(order.filled_volume, order.volume - current_vol)
        if order.state == OrderState.FILLED and current_vol is None:
            order.filled_volume = order.volume

        order.raw.update(push_data)

        if order.state != old_state:
            self._fire_state_change(order, old_state)

    def sync_from_snapshot(self, snapshot: dict[str, Any], *, complete: bool = False) -> None:
        """Converge tracked orders from a ``get_positions_and_orders()`` snapshot.

        Consumes ``{"positions": [...], "orders": [...]}`` (missing keys are
        treated as empty lists), processing orders first, then positions,
        then expiry. Feed fresh-session snapshots on build 6380 (in-session
        cmd=4 data may be stale). With ``complete=True``, non-terminal orders
        absent from both lists become ``EXPIRED``; an incomplete snapshot
        never expires anything.
        """
        orders_list = snapshot.get("orders") or []
        positions_list = snapshot.get("positions") or []
        order_ids_seen: set[int] = set()
        position_order_ids_seen: set[int] = set()

        for record in orders_list:
            if not isinstance(record, Mapping):
                continue
            try:
                order_id = int(record.get("trade_order") or 0)
            except (TypeError, ValueError):
                continue
            if not order_id:
                continue
            order_ids_seen.add(order_id)
            existing = self._orders.get(order_id)
            is_new = existing is None
            if existing is None:
                raw_initial = record.get("volume_initial")
                initial_vol = _coerce_finite_float(raw_initial)
                if initial_vol is None or initial_vol <= 0.0 or isinstance(raw_initial, bool):
                    continue
                if isinstance(raw_initial, int) and initial_vol >= 10_000.0:
                    new_volume = initial_vol / 10**8
                else:
                    new_volume = initial_vol
                if new_volume <= 0.0:
                    continue
                order = TrackedOrder(order_id=order_id, symbol="", order_type=0, volume=new_volume, price=0.0)
                self._orders[order_id] = order
            else:
                order = existing
            is_terminal = order.state in _TERMINAL_STATES
            old_state = order.state

            if record.get("trade_symbol") is not None:
                order.symbol = str(record["trade_symbol"])
            if record.get("order_type") is not None:
                try:
                    order.order_type = int(record["order_type"])
                except (TypeError, ValueError):
                    pass
            price_order = _coerce_finite_float(record.get("price_order")) if "price_order" in record else None
            if price_order is not None:
                order.price = price_order

            if not is_terminal:
                if "order_state" in record:
                    state_val: Any = record.get("order_state")
                    try:
                        mapped_state = _PUSH_STATE_MAP.get(state_val)
                    except TypeError:
                        mapped_state = None
                    if mapped_state is not None:
                        order.state = mapped_state
                remaining: float | None = None
                if "volume_current" in record:
                    remaining = _resolve_push_volume(
                        record.get("volume_current"), record.get("volume_initial"), order.volume
                    )
                    if remaining is not None:
                        order.filled_volume = max(order.filled_volume, order.volume - remaining)
                if remaining is None and order.state == OrderState.FILLED:
                    order.filled_volume = order.volume

            if "price_sl" in record:
                sl_value = _coerce_finite_float(record.get("price_sl"))
                if sl_value is not None:
                    order.sl = sl_value
            if "price_tp" in record:
                tp_value = _coerce_finite_float(record.get("price_tp"))
                if tp_value is not None:
                    order.tp = tp_value
            if record.get("comment") is not None:
                order.comment = str(record["comment"])
            order.raw.update(record)

            if not is_new and not is_terminal and order.state != old_state:
                self._fire_state_change(order, old_state)

        for record in positions_list:
            if not isinstance(record, Mapping):
                continue
            try:
                pos_order_id = int(record.get("trade_order") or 0)
            except (TypeError, ValueError):
                continue
            if not pos_order_id:
                continue
            position_order_ids_seen.add(pos_order_id)
            pos_order = self._orders.get(pos_order_id)
            if pos_order is None or pos_order.state in _TERMINAL_STATES:
                continue
            denominator = pos_order.raw.get("volume_initial")
            if denominator is not None:
                scaled = _resolve_push_volume(record.get("trade_volume"), denominator, pos_order.volume)
            else:
                scaled = pos_order.volume
            if scaled is not None:
                pos_order.filled_volume = max(pos_order.filled_volume, scaled)
            if pos_order.fill_price == 0.0 and "price_open" in record:
                open_price = _coerce_finite_float(record.get("price_open"))
                if open_price is not None and open_price > 0.0:
                    pos_order.fill_price = open_price

        if not complete:
            return
        for tracked in list(self._orders.values()):
            if tracked.state in _TERMINAL_STATES:
                continue
            if tracked.order_id in order_ids_seen or tracked.order_id in position_order_ids_seen:
                continue
            expiry_old_state = tracked.state
            tracked.state = OrderState.EXPIRED
            self._fire_state_change(tracked, expiry_old_state)

    # -- Query methods --

    def get_order(self, order_id: int) -> TrackedOrder | None:
        """Return a tracked order by ID, or ``None`` if not found."""
        return self._orders.get(order_id)

    def get_orders(self, state: OrderState | None = None) -> list[TrackedOrder]:
        """Return all tracked orders, optionally filtered by *state*."""
        if state is None:
            return list(self._orders.values())
        return [o for o in self._orders.values() if o.state == state]

    def get_position(self, symbol: str) -> PositionSummary | None:
        """Return a local position summary for *symbol*, or ``None``.

        .. deprecated:: 1.0.5
           This local summary is never populated by :class:`OrderManager` and
           will be removed in 2.0.0. Use :meth:`MT5WebClient.get_positions` for
           authoritative positions.
        """
        warnings.warn(
            "OrderManager.get_position() returns a local summary that is never populated; "
            "it is deprecated since 1.0.5 and will be removed in 2.0.0. "
            "Use MT5WebClient.get_positions() for authoritative positions.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._positions.get(symbol)

    def get_positions(self) -> list[PositionSummary]:
        """Return all local position summaries.

        .. deprecated:: 1.0.5
           These local summaries are never populated by :class:`OrderManager`
           and will be removed in 2.0.0. Use :meth:`MT5WebClient.get_positions`
           for authoritative positions.
        """
        warnings.warn(
            "OrderManager.get_positions() returns local summaries that are never populated; "
            "they are deprecated since 1.0.5 and will be removed in 2.0.0. "
            "Use MT5WebClient.get_positions() for authoritative positions.",
            DeprecationWarning,
            stacklevel=2,
        )
        return list(self._positions.values())

    # -- Callbacks --

    def on_state_change(self, callback: Callable[[TrackedOrder, OrderState], Any]) -> None:
        """Register a callback for order state changes.

        The callback receives ``(order, old_state)`` where *order*
        already reflects the new state.
        """
        self._state_change_callbacks.append(callback)

    def _fire_state_change(self, order: TrackedOrder, old_state: OrderState) -> None:
        """Invoke registered state-change callbacks."""
        for cb in self._state_change_callbacks:
            try:
                cb(order, old_state)
            except Exception as exc:
                logger.error("state_change callback error: %s", exc)

    # -- Housekeeping --

    def clear(self) -> None:
        """Clear all tracked orders and positions."""
        self._orders.clear()
        self._positions.clear()
        self._event_buffer.clear()
        logger.debug("order manager cleared")
