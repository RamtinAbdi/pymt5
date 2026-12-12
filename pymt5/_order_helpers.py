"""Order convenience methods mixin for MT5WebClient.

Provides shortcut methods for common order types: market, limit, stop,
stop-limit, position close, position modify, and pending order management.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymt5._logging import get_logger
from pymt5._validation import validate_price, validate_symbol_name, validate_volume
from pymt5.constants import (
    ORDER_FILLING_FOK,
    ORDER_FILLING_IOC,
    ORDER_FILLING_RETURN,
    ORDER_TIME_GTC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_BUY_LIMIT,
    ORDER_TYPE_BUY_STOP,
    ORDER_TYPE_BUY_STOP_LIMIT,
    ORDER_TYPE_SELL,
    ORDER_TYPE_SELL_LIMIT,
    ORDER_TYPE_SELL_STOP,
    ORDER_TYPE_SELL_STOP_LIMIT,
    POSITION_TYPE_BUY,
    POSITION_TYPE_SELL,
    TRADE_ACTION_CLOSE_BY,
    TRADE_ACTION_DEAL,
    TRADE_ACTION_MARKET_DEAL,
    TRADE_ACTION_MODIFY,
    TRADE_ACTION_PENDING,
    TRADE_ACTION_REMOVE,
    TRADE_ACTION_SLTP,
)
from pymt5.exceptions import ValidationError

if TYPE_CHECKING:
    from pymt5.types import Record, RecordList, SymbolInfo, TradeResult

logger = get_logger("pymt5.client")


def _decode_filling_flags(flags: int | None) -> frozenset[int] | None:
    """Decode trade_fill_flags bits to filling modes (parent-pinned decode)."""
    if flags is None:
        return None
    modes: set[int] = set()
    if flags & 1:
        modes.add(ORDER_FILLING_FOK)
    if flags & 2:
        modes.add(ORDER_FILLING_RETURN)
    if flags & 4:
        modes.add(ORDER_FILLING_IOC)
    return frozenset(modes) if modes else None


class _OrderHelpersMixin:
    """Mixin providing order convenience methods for MT5WebClient.

    Depends on methods from ``_TradingMixin``:
    - ``trade_request(...)``
    - ``get_positions()``

    Depends on attributes from ``MT5WebClient``:
    - ``_symbols: dict[str, SymbolInfo]``
    """

    _symbols: dict[str, SymbolInfo]
    _full_symbols: dict[str, Record]

    if TYPE_CHECKING:

        async def trade_request(
            self,
            *,
            action_id: int = ...,
            trade_action: int = ...,
            symbol: str = ...,
            volume: int = ...,
            digits: int = ...,
            order: int = ...,
            trade_type: int = ...,
            type_filling: int = ...,
            type_time: int = ...,
            type_flags: int = ...,
            type_reason: int = ...,
            price_order: float = ...,
            price_trigger: float = ...,
            price_sl: float = ...,
            price_tp: float = ...,
            deviation: int = ...,
            comment: str = ...,
            position_id: int = ...,
            position_by: int = ...,
            time_expiration: int = ...,
        ) -> TradeResult: ...
        async def get_positions(self) -> RecordList: ...
        async def get_orders(self) -> RecordList: ...
        def _effective_trade_protocol(self) -> str: ...

    def _resolve_digits(self, symbol: str, digits: int | None) -> int:
        """Resolve digits from cache or explicit parameter."""
        if digits is not None:
            return digits
        info = self._symbols.get(symbol)
        return info.digits if info else 5

    def _resolve_filling(self, symbol: str, filling: int | None) -> int:
        """Resolve filling: explicit override wins; pending orders resolve to RETURN."""
        if filling is not None:
            return filling
        full_symbols = getattr(self, "_full_symbols", {}) or {}
        record = full_symbols.get(symbol) if isinstance(full_symbols, dict) else None
        flags = record.get("filling_mode") if record is not None else None
        decoded = _decode_filling_flags(flags)
        if decoded is not None:
            if ORDER_FILLING_RETURN not in decoded:
                logger.debug(
                    "pending order on %s using ORDER_FILLING_RETURN(2) despite filling_mode=%r",
                    symbol,
                    flags,
                )
            return ORDER_FILLING_RETURN
        logger.warning(
            "filling_mode unavailable for %s (flags=%r); falling back to ORDER_FILLING_RETURN(2)",
            symbol,
            flags,
        )
        return ORDER_FILLING_RETURN

    def _market_trade_action(self) -> int:
        return TRADE_ACTION_MARKET_DEAL if self._effective_trade_protocol() == "build_6090" else TRADE_ACTION_DEAL

    @staticmethod
    def _volume_to_lots(volume: float, precision: int = 8) -> int:
        """Convert lots (e.g. 0.01) to MT5 integer volume.

        MT5 Web Terminal uses integer volumes where the value represents
        volume * 10^precision. The default precision=8 is based on the
        MetaQuotes demo server (1.0 lot = 100000000).
        """
        return int(round(volume * (10**precision)))

    async def _place_order(
        self,
        *,
        trade_action: int,
        symbol: str,
        volume: float,
        trade_type: int,
        digits: int | None = None,
        price: float = 0.0,
        trigger_price: float = 0.0,
        sl: float = 0.0,
        tp: float = 0.0,
        deviation: int = 0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        magic: int = 0,
        action_id: int = 0,
        type_flags: int = 0,
    ) -> TradeResult:
        """Validate and submit an order through the low-level trade API.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        validate_symbol_name(symbol)
        if trade_action in (TRADE_ACTION_DEAL, TRADE_ACTION_MARKET_DEAL, TRADE_ACTION_PENDING):
            validate_volume(volume)
        if trade_action == TRADE_ACTION_PENDING:
            validate_price(price, "price")
            if trade_type in {ORDER_TYPE_BUY_STOP_LIMIT, ORDER_TYPE_SELL_STOP_LIMIT}:
                validate_price(trigger_price, "trigger_price")
        if filling is None:
            resolved_filling = (
                self._resolve_filling(symbol, None) if trade_action == TRADE_ACTION_PENDING else ORDER_FILLING_FOK
            )
        else:
            resolved_filling = filling
        d = self._resolve_digits(symbol, digits)
        return await self.trade_request(
            action_id=action_id,
            trade_action=trade_action,
            symbol=symbol,
            volume=self._volume_to_lots(volume),
            digits=d,
            trade_type=trade_type,
            type_filling=resolved_filling,
            type_time=time_type,
            type_flags=type_flags,
            price_order=price,
            price_trigger=trigger_price,
            price_sl=sl,
            price_tp=tp,
            deviation=deviation,
            comment=comment,
            time_expiration=expiration,
            type_reason=magic,
        )

    async def buy_market(
        self,
        symbol: str,
        volume: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        deviation: int = 20,
        comment: str = "",
        filling: int = ORDER_FILLING_FOK,
        digits: int | None = None,
        magic: int = 0,
        action_id: int = 0,
        type_flags: int = 0,
    ) -> TradeResult:
        """Place a market buy order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=self._market_trade_action(),
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_BUY,
            digits=digits,
            sl=sl,
            tp=tp,
            deviation=deviation,
            comment=comment,
            filling=filling,
            magic=magic,
            action_id=action_id,
            type_flags=type_flags,
        )

    async def sell_market(
        self,
        symbol: str,
        volume: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        deviation: int = 20,
        comment: str = "",
        filling: int = ORDER_FILLING_FOK,
        digits: int | None = None,
        magic: int = 0,
        action_id: int = 0,
        type_flags: int = 0,
    ) -> TradeResult:
        """Place a market sell order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=self._market_trade_action(),
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_SELL,
            digits=digits,
            sl=sl,
            tp=tp,
            deviation=deviation,
            comment=comment,
            filling=filling,
            magic=magic,
            action_id=action_id,
            type_flags=type_flags,
        )

    async def buy_limit(
        self,
        symbol: str,
        volume: float,
        price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a buy limit pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_BUY_LIMIT,
            digits=digits,
            price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def sell_limit(
        self,
        symbol: str,
        volume: float,
        price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a sell limit pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_SELL_LIMIT,
            digits=digits,
            price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def buy_stop(
        self,
        symbol: str,
        volume: float,
        price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a buy stop pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_BUY_STOP,
            digits=digits,
            price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def sell_stop(
        self,
        symbol: str,
        volume: float,
        price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a sell stop pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_SELL_STOP,
            digits=digits,
            price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def buy_stop_limit(
        self,
        symbol: str,
        volume: float,
        price: float,
        stop_limit_price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a buy stop-limit pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.

        Args:
            symbol: Symbol to trade.
            volume: Order volume in lots.
            price: Stop price that triggers the limit order.
            stop_limit_price: Limit price used after the stop is triggered.
            sl: Stop-loss price, or ``0.0`` when not set.
            tp: Take-profit price, or ``0.0`` when not set.
            comment: Optional order comment.
            filling: Numeric order filling mode.
            time_type: Numeric order expiration policy.
            expiration: Expiration timestamp for applicable expiration policies.
            digits: Price precision override, or ``None`` to resolve it from
                the symbol metadata.
            magic: Caller-defined order identifier.

        Returns:
            The parsed trade response.

        Raises:
            ValidationError: If the symbol, volume, or limit price is invalid.

        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_BUY_STOP_LIMIT,
            digits=digits,
            price=stop_limit_price,
            trigger_price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def sell_stop_limit(
        self,
        symbol: str,
        volume: float,
        price: float,
        stop_limit_price: float,
        *,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "",
        filling: int | None = None,
        time_type: int = ORDER_TIME_GTC,
        expiration: int = 0,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Place a sell stop-limit pending order.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.

        Args:
            symbol: Symbol to trade.
            volume: Order volume in lots.
            price: Stop price that triggers the limit order.
            stop_limit_price: Limit price used after the stop is triggered.
            sl: Stop-loss price, or ``0.0`` when not set.
            tp: Take-profit price, or ``0.0`` when not set.
            comment: Optional order comment.
            filling: Numeric order filling mode.
            time_type: Numeric order expiration policy.
            expiration: Expiration timestamp for applicable expiration policies.
            digits: Price precision override, or ``None`` to resolve it from
                the symbol metadata.
            magic: Caller-defined order identifier.

        Returns:
            The parsed trade response.

        Raises:
            ValidationError: If the symbol, volume, or limit price is invalid.

        """
        return await self._place_order(
            trade_action=TRADE_ACTION_PENDING,
            symbol=symbol,
            volume=volume,
            trade_type=ORDER_TYPE_SELL_STOP_LIMIT,
            digits=digits,
            price=stop_limit_price,
            trigger_price=price,
            sl=sl,
            tp=tp,
            comment=comment,
            filling=filling,
            time_type=time_type,
            expiration=expiration,
            magic=magic,
        )

    async def close_position(
        self,
        symbol: str,
        position_id: int,
        volume: float,
        *,
        order_type: int | None = None,
        deviation: int = 20,
        comment: str = "",
        filling: int = ORDER_FILLING_FOK,
        digits: int | None = None,
        magic: int = 0,
        action_id: int = 0,
        type_flags: int = 0,
    ) -> TradeResult:
        """Close a position by placing an opposite market order.

        Always resolves the live position first, even when order_type is given:
        raises ValidationError before sending when the position is not found,
        its symbol does not match, its direction is unknown, the position
        query fails, an explicit order_type is not the required opposite
        type, or the requested volume exceeds the position's trade_volume.
        The volume comparison is in integer wire units (requested lots vs
        trade_volume); a missing/None/<= 0 trade_volume fails closed with
        ValidationError. If order_type is not specified, auto-detects
        direction from open positions: BUY positions are closed with SELL
        and vice versa.

        On build 6380 the lookup is a fresh server-side fetch per call
        (via get_positions()) against the server-side login snapshot, so a
        position opened in the same session may not be found.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        validate_symbol_name(symbol)
        validate_volume(volume)
        if position_id <= 0:
            raise ValidationError(f"position_id must be > 0 to close a position, got {position_id}")
        d = self._resolve_digits(symbol, digits)
        record, required_ot = await self._resolve_close_target(position_id, symbol)
        if order_type is not None and order_type != required_ot:
            raise ValidationError(
                f"order_type={order_type} does not close position_id={position_id}; "
                f"required opposite type is {required_ot}"
            )
        ot = order_type if order_type is not None else required_ot
        tv = record.get("trade_volume")
        if tv is None or int(tv) <= 0:
            raise ValidationError(f"position_id={position_id} has missing or zero trade_volume: {tv!r}")
        requested = self._volume_to_lots(volume)
        if requested > int(tv):
            raise ValidationError(
                f"close volume {requested} (wire units) exceeds position_id={position_id} trade_volume {int(tv)}"
            )
        return await self.trade_request(
            action_id=action_id,
            trade_action=self._market_trade_action(),
            symbol=symbol,
            volume=self._volume_to_lots(volume),
            digits=d,
            trade_type=ot,
            type_filling=filling,
            type_flags=type_flags,
            deviation=deviation,
            comment=comment,
            position_id=position_id,
            type_reason=magic,
        )

    async def _resolve_close_target(self, position_id: int, symbol: str) -> tuple[Record, int]:
        """Resolve the live position record and opposite order type needed to close it."""
        try:
            positions = await self.get_positions()
        except Exception as exc:
            raise ValidationError(f"unable to query positions for position_id={position_id}") from exc
        for position in positions:
            if position.get("position_id") == position_id:
                position_symbol = position.get("trade_symbol")
                if not position_symbol or position_symbol != symbol:
                    raise ValidationError(
                        f"symbol mismatch for position_id={position_id}: "
                        f"requested {symbol!r}, position has {position_symbol!r}"
                    )
                direction = position.get("trade_action")
                if direction == POSITION_TYPE_SELL:
                    return position, ORDER_TYPE_BUY
                if direction == POSITION_TYPE_BUY:
                    return position, ORDER_TYPE_SELL
                raise ValidationError(f"unknown direction for position_id={position_id}: {direction!r}")
        raise ValidationError(f"position_id={position_id} not found in open positions")

    async def _detect_close_direction(self, position_id: int, symbol: str) -> int:
        """Detect the order type needed to close a position (opposite direction)."""
        _record, opposite_type = await self._resolve_close_target(position_id, symbol)
        return opposite_type

    async def close_position_by(
        self,
        symbol: str,
        position_id: int,
        position_by: int,
        *,
        filling: int = ORDER_FILLING_FOK,
        digits: int | None = None,
        magic: int = 0,
    ) -> TradeResult:
        """Close a position by an opposite position (close-by).

        This closes position_id using the opposite position position_by.
        Both positions must be for the same symbol but in opposite directions.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        validate_symbol_name(symbol)
        d = self._resolve_digits(symbol, digits)
        return await self.trade_request(
            trade_action=TRADE_ACTION_CLOSE_BY,
            symbol=symbol,
            digits=d,
            type_filling=filling,
            position_id=position_id,
            position_by=position_by,
            type_reason=magic,
        )

    async def modify_position_sltp(
        self,
        symbol: str,
        position_id: int,
        sl: float = 0.0,
        tp: float = 0.0,
    ) -> TradeResult:
        """Modify stop-loss and take-profit of an open position.

        cmd=12 ack alone does not prove execution on build 6380; check `ack_only` and reconcile via
        pushes/fresh snapshot.
        """
        validate_symbol_name(symbol)
        return await self.trade_request(
            trade_action=TRADE_ACTION_SLTP,
            symbol=symbol,
            position_id=position_id,
            price_sl=sl,
            price_tp=tp,
        )

    async def _fetch_live_order_record(self, order: int) -> Record:
        """Fetch the live pending-order record for ``order`` or raise ValidationError."""
        try:
            orders = await self.get_orders()
        except Exception as exc:
            raise ValidationError(f"unable to query orders for order={order}") from exc
        for item in orders:
            if int(item.get("trade_order", 0) or 0) == int(order):
                return item
        raise ValidationError(f"pending order {order} not found in open orders")

    async def modify_pending_order(
        self,
        symbol: str,
        order: int,
        price: float,
        *,
        sl: float | None = None,
        tp: float | None = None,
        time_type: int | None = None,
        expiration: int | None = None,
        digits: int | None = None,
        filling: int | None = None,
        trade_type: int | None = None,
    ) -> TradeResult:
        """Modify a pending order's price, SL, TP, or expiration.

        Omitted ``sl``, ``tp``, ``time_type``, and ``expiration`` (``None``) preserve the live
        order's ``price_sl``, ``price_tp``, ``type_time``, and ``time_expiration``; pass explicit
        ``0.0`` / ``0`` to clear them.

        retcode 0 with zero ids (ack_only) does not prove execution — verify by fresh-session snapshot or
        comment-tagged push
        """
        validate_symbol_name(symbol)
        validate_price(price)
        live = await self._fetch_live_order_record(order)
        live_symbol = live.get("trade_symbol")
        if live_symbol is not None and live_symbol != symbol:
            raise ValidationError(
                f"symbol mismatch for order={order}: requested {symbol!r}, live order has {live_symbol!r}"
            )
        if digits is not None:
            resolved_digits = digits
        elif live.get("digits") is not None:
            resolved_digits = live["digits"]
        else:
            resolved_digits = self._resolve_digits(symbol, None)
        if trade_type is not None:
            resolved_trade_type = trade_type
        elif live.get("order_type") is not None:
            resolved_trade_type = live["order_type"]
        else:
            resolved_trade_type = 0
        if filling is not None:
            resolved_filling = filling
        elif live.get("type_filling") is not None:
            resolved_filling = live["type_filling"]
        else:
            resolved_filling = self._resolve_filling(symbol, None)
        resolved_sl = sl if sl is not None else (float(live["price_sl"]) if live.get("price_sl") is not None else 0.0)
        resolved_tp = tp if tp is not None else (float(live["price_tp"]) if live.get("price_tp") is not None else 0.0)
        resolved_time_type = (
            time_type
            if time_type is not None
            else (int(live["type_time"]) if live.get("type_time") is not None else ORDER_TIME_GTC)
        )
        resolved_expiration = (
            expiration
            if expiration is not None
            else (int(live["time_expiration"]) if live.get("time_expiration") is not None else 0)
        )
        live_volume = live.get("volume_current")
        return await self.trade_request(
            trade_action=TRADE_ACTION_MODIFY,
            symbol=symbol,
            volume=live_volume if live_volume is not None else 0,
            digits=resolved_digits,
            order=order,
            trade_type=resolved_trade_type,
            type_filling=resolved_filling,
            price_order=price,
            price_sl=resolved_sl,
            price_tp=resolved_tp,
            type_time=resolved_time_type,
            time_expiration=resolved_expiration,
        )

    async def cancel_pending_order(
        self,
        order: int,
        *,
        symbol: str | None = None,
        digits: int | None = None,
        filling: int | None = None,
        trade_type: int | None = None,
    ) -> TradeResult:
        """Cancel/remove a pending order.

        retcode 0 with zero ids (ack_only) does not prove execution — verify by fresh-session snapshot or
        comment-tagged push
        """
        if symbol is not None:
            validate_symbol_name(symbol)
        live = await self._fetch_live_order_record(order)
        live_symbol = live.get("trade_symbol")
        if symbol is not None and live_symbol is not None and live_symbol != symbol:
            raise ValidationError(
                f"symbol mismatch for order={order}: requested {symbol!r}, live order has {live_symbol!r}"
            )
        resolved_symbol = symbol if symbol is not None else (live_symbol if live_symbol is not None else "")
        if digits is not None:
            resolved_digits = digits
        elif live.get("digits") is not None:
            resolved_digits = live["digits"]
        else:
            resolved_digits = self._resolve_digits(resolved_symbol, None)
        if trade_type is not None:
            resolved_trade_type = trade_type
        elif live.get("order_type") is not None:
            resolved_trade_type = live["order_type"]
        else:
            resolved_trade_type = ORDER_TYPE_BUY_LIMIT
        if filling is not None:
            resolved_filling = filling
        elif live.get("type_filling") is not None:
            resolved_filling = live["type_filling"]
        else:
            resolved_filling = self._resolve_filling(resolved_symbol, None)
        live_volume = live.get("volume_current")
        return await self.trade_request(
            trade_action=TRADE_ACTION_REMOVE,
            symbol=resolved_symbol,
            volume=live_volume if live_volume is not None else 1000000,
            digits=resolved_digits,
            order=order,
            trade_type=resolved_trade_type,
            type_filling=resolved_filling,
        )
