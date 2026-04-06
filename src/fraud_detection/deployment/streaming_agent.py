from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Callable


class AgenticStreamer:
    """Simulate an asynchronous transaction stream for real-time scoring."""

    def __init__(self, transaction_generator: AsyncIterator[dict[str, float]], scorer: Callable[[dict[str, float]], Any], interval_seconds: float = 1.0) -> None:
        self.transaction_generator = transaction_generator
        self.scorer = scorer
        self.interval_seconds = interval_seconds
        self._running = False

    async def start(self) -> None:
        self._running = True
        async for transaction in self.transaction_generator:
            if not self._running:
                break
            result = self.scorer(transaction)
            self._handle_result(transaction, result)
            await asyncio.sleep(self.interval_seconds)

    def stop(self) -> None:
        self._running = False

    def _handle_result(self, transaction: dict[str, float], result: Any) -> None:
        print(f"Streamed transaction scored: {result}")
