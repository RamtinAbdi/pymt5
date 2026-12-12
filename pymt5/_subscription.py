"""Subscription lifecycle manager for tick and book subscriptions.

Provides :class:`SubscriptionHandle` — an async context manager that
automatically unsubscribes when exiting the ``async with`` block.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from types import TracebackType
from typing import Any

from pymt5._logging import get_logger
from pymt5.exceptions import MT5ConnectionError, ProtocolError, SessionError

logger = get_logger("pymt5.subscription")


class SubscriptionHandle:
    """Manages the lifecycle of a tick or book subscription.

    Usage::

        handle = await client.subscribe_ticks_managed([symbol_id])
        async with handle:
            # subscribed here
            ...
        # automatically unsubscribed here

    Or without a context manager::

        handle = await client.subscribe_ticks_managed([symbol_id])
        # ... later ...
        await handle.unsubscribe()

    Final-empty unsubscribe note: on observed 6380 servers (demo
    evidence, ticks only), unsubscribing the final tick set (empty
    remaining set) is rejected with ``code=1``. The same shape for book
    (command 22) is an explicit assumption — same shape, no demo
    evidence that a final-empty book unsubscribe is rejected.
    Disconnect is the cleanup path for the final empty set.

    ``__aexit__`` taxonomy: when the block raised, any cleanup
    exception is warning-logged and suppressed (the handle is spent)
    so the in-block exception is never masked. With no block
    exception, only ``ProtocolError`` with ``code==1`` and
    ``command in (7, 22)``, plus ``SessionError`` and
    ``MT5ConnectionError`` (dead transport), are warning-logged and
    suppressed; every other cleanup exception propagates with the
    handle left active. Explicit :meth:`unsubscribe` outside
    ``__aexit__`` remains strict and retryable (except the
    stale-session-token no-op below).
    """

    def __init__(
        self,
        ids: list[int],
        unsubscribe_fn: Callable[[list[int]], Coroutine[Any, Any, None]],
        *,
        session_token: Callable[[], tuple[object, int]] | None = None,
    ) -> None:
        """Initialize an active subscription handle.

        Args:
            ids: Symbol identifiers covered by the subscription. The list is
                copied so later caller mutations do not change the handle.
            unsubscribe_fn: Coroutine function called with the stored IDs when
                the subscription is closed.
            session_token: Optional callable returning the
                ``(transport identity, generation)`` tuple for the
                subscribing session. Captured once (one call) at
                construction; a later mismatch makes
                :meth:`unsubscribe` a no-op so a stale handle cannot
                unsubscribe ids on a newer (reconnected) session.

        """
        self._ids = list(ids)
        self._unsubscribe_fn = unsubscribe_fn
        self._active = True
        self._lock = asyncio.Lock()
        self._session_token = session_token
        self._captured_token: tuple[object, int] | None = session_token() if session_token is not None else None

    @property
    def ids(self) -> list[int]:
        """Symbol IDs covered by this subscription."""
        return list(self._ids)

    @property
    def active(self) -> bool:
        """Whether the subscription is still active."""
        return self._active

    async def unsubscribe(self) -> None:
        """Explicitly unsubscribe. Idempotent."""
        async with self._lock:
            if self._active:
                if self._session_token is not None and self._session_token() != self._captured_token:
                    logger.debug("subscription handle session token is stale; skipping unsubscribe")
                    self._active = False
                    return
                await self._unsubscribe_fn(self._ids)
                self._active = False

    async def __aenter__(self) -> SubscriptionHandle:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        del exc, tb
        try:
            await self.unsubscribe()
        except Exception as cleanup_exc:
            if exc_type is not None:
                logger.warning(
                    "subscription cleanup failed during block exception; suppressing cleanup error: %s",
                    cleanup_exc,
                )
                self._active = False
                return False
            if (
                isinstance(cleanup_exc, ProtocolError) and cleanup_exc.code == 1 and cleanup_exc.command in (7, 22)
            ) or isinstance(cleanup_exc, (SessionError, MT5ConnectionError)):
                logger.warning(
                    "subscription cleanup failed on dead or rejected session; suppressing cleanup error: %s",
                    cleanup_exc,
                )
                self._active = False
                return False
            raise
        return False
