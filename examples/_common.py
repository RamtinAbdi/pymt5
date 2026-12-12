"""Shared connection boilerplate for examples 01-07 (offline import only)."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from pymt5 import AuthenticationError, MT5ConnectionError, MT5WebClient, PyMT5Error, TradeError

SERVER = os.environ["PYMT5_SERVER"]  # name only; value from env as today


@asynccontextmanager
async def connect_client(**kwargs):
    async with MT5WebClient(uri=SERVER, timeout=30, **kwargs) as client:
        yield client


def run(coro, extra=()):
    log = logging.getLogger(__name__)
    try:
        asyncio.run(coro)
    except extra as e:  # extra checked before the trio (TradeError subclasses PyMT5Error)
        log.error(f"Trade failed: {e}") if isinstance(e, TradeError) else log.error(f"{type(e).__name__} failed: {e}")
    except MT5ConnectionError as e:
        log.error(f"Connection failed: {e}")
    except AuthenticationError as e:
        log.error(f"Login failed: {e}")
    except PyMT5Error as e:
        log.error(f"MT5 error: {e}")
