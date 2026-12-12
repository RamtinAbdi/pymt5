"""Asynchronous Python client for the MT5 Web Terminal.

The package implements the reverse-engineered encrypted WebSocket binary protocol.
"""

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("mt5-web-client")
except ImportError:
    __version__ = "1.1.0"

from pymt5._dataframe import to_dataframe
from pymt5._metrics import MetricsCollector
from pymt5._order_manager import OrderManager, OrderState, PositionSummary, TrackedOrder
from pymt5._pool import MT5ConnectionPool, PoolAccount
from pymt5._subscription import SubscriptionHandle
from pymt5.client import (
    AccountDocument,
    AccountInfo,
    AccountOpeningRequest,
    DemoAccountRequest,
    MT5WebClient,
    OpenAccountResult,
    RealAccountRequest,
    SymbolInfo,
    TradeResult,
    VerificationStatus,
)
from pymt5.constants import *  # noqa: F403 - constants re-exported via pymt5.constants.__all__ (Step 2A, surface-identical)
from pymt5.constants import __all__ as _CONSTANTS_ALL
from pymt5.events import AccountEvent, BookEvent, HealthStatus, TickEvent, TradeResultEvent
from pymt5.exceptions import (
    AuthenticationError,
    MT5ConnectionError,
    MT5TimeoutError,
    ProtocolError,
    PyMT5Error,
    SessionError,
    SymbolNotFoundError,
    TradeError,
    ValidationError,
)
from pymt5.transport import TransportState

__all__ = [
    "MT5WebClient",
    "TradeResult",
    "SymbolInfo",
    "AccountInfo",
    "VerificationStatus",
    "OpenAccountResult",
    "AccountOpeningRequest",
    "DemoAccountRequest",
    "RealAccountRequest",
    "AccountDocument",
    "PyMT5Error",
    "MT5ConnectionError",
    "AuthenticationError",
    "TradeError",
    "ProtocolError",
    "SymbolNotFoundError",
    "ValidationError",
    "SessionError",
    "MT5TimeoutError",
    "TransportState",
    "SubscriptionHandle",
    "to_dataframe",
    "TickEvent",
    "BookEvent",
    "TradeResultEvent",
    "AccountEvent",
    "HealthStatus",
    "MetricsCollector",
    "OrderManager",
    "OrderState",
    "TrackedOrder",
    "PositionSummary",
    "MT5ConnectionPool",
    "PoolAccount",
] + _CONSTANTS_ALL
del _CONSTANTS_ALL
