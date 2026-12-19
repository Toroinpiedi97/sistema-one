from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import Any

import anyio
import httpx

DisconnectChecker = Callable[[], Awaitable[bool]]

_EOF = object()
_DISCONNECTED = object()
_QueueItem = bytes | BaseException | object


async def _close_aiter_safely(aiter: AsyncIterator[bytes]) -> None:
    aclose = getattr(aiter, "aclose", None)
    if callable(aclose):
        with anyio.CancelScope(shield=True):
            with suppress(BaseException):
                await aclose()


async def _abort_send_task(send_task: asyncio.Task[httpx.Response]) -> None:
    """Cancella send_task (se attivo) e chiude la Response anche in caso di completamento simultaneo."""
    if not send_task.done():
        send_task.cancel()
    with anyio.CancelScope(shield=True):
        with suppress(BaseException):
            resp = await send_task
            await resp.aclose()


async def send_with_disconnect_guard(
    client: httpx.AsyncClient,
    request: httpx.Request,
    *,
    stream: bool,
    is_disconnected: DisconnectChecker | None,
    poll_interval_s: float = 0.25,
) -> httpx.Response:
    """Inoltra la richiesta upstream monitorando la disconnessione client durante il prefill senza leak di socket."""
    if is_disconnected is None:
        return await client.send(request, stream=stream)
    if await is_disconnected():
        raise asyncio.CancelledError("Client già disconnesso prima del prefill upstream")

    send_task: asyncio.Task[httpx.Response] = asyncio.create_task(client.send(request, stream=stream))
    try:
        while not send_task.done():
            done, _ = await asyncio.wait({send_task}, timeout=poll_interval_s)
            if done:
                break
            if await is_disconnected():
                await _abort_send_task(send_task)
                raise asyncio.CancelledError("Client disconnesso durante il prefill upstream")
        return await send_task
    except BaseException:
        if not send_task.done() or send_task.cancelled():
            await _abort_send_task(send_task)
        elif send_task.exception() is None:
            await _abort_send_task(send_task)
        raise


def _force_enqueue_signal(queue: asyncio.Queue[_QueueItem], signal: object) -> None:
    while queue.full():
        with suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    queue.put_nowait(signal)


async def _produce_chunks(aiter: AsyncIterator[bytes], queue: asyncio.Queue[_QueueItem]) -> None:
    """Unico task proprietario di `aiter`: legge i chunk applicando backpressure e chiude `aiter` nello stesso task."""
    try:
        async for chunk in aiter:
            await queue.put(chunk)
        await queue.put(_EOF)
    except asyncio.CancelledError:
        raise
    except BaseException as exc:
        _force_enqueue_signal(queue, exc)
    finally:
        await _close_aiter_safely(aiter)


async def _watch_disconnect(
    is_disconnected: DisconnectChecker,
    producer_task: asyncio.Task[None],
    queue: asyncio.Queue[_QueueItem],
    poll_interval_s: float,
) -> None:
    """Unico task lettore di `is_disconnected()` durante lo stream (serializza `Request._receive()`)."""
    while not producer_task.done():
        await asyncio.sleep(poll_interval_s)
        if producer_task.done():
            return
        if await is_disconnected():
            producer_task.cancel()
            _force_enqueue_signal(queue, _DISCONNECTED)
            return


async def _shutdown_tasks(*tasks: asyncio.Task[Any] | None) -> None:
    pending = [t for t in tasks if t is not None and not t.done()]
    for task in pending:
        task.cancel()
    all_tasks = [t for t in tasks if t is not None]
    if all_tasks:
        with anyio.CancelScope(shield=True):
            await asyncio.gather(*all_tasks, return_exceptions=True)


async def iter_bytes_with_disconnect_guard(
    aiter: AsyncIterator[bytes],
    is_disconnected: DisconnectChecker | None,
    *,
    poll_interval_s: float = 0.25,
    queue_maxsize: int = 8,
) -> AsyncIterator[bytes]:
    """Stream full-duplex zero-allocazione-per-chunk: interrompe anche durante stall inter-token senza race su `aclose`."""
    if is_disconnected is None:
        try:
            async for chunk in aiter:
                yield chunk
        finally:
            await _close_aiter_safely(aiter)
        return

    if await is_disconnected():
        await _close_aiter_safely(aiter)
        raise asyncio.CancelledError("Client già disconnesso all'inizio dello stream")

    queue: asyncio.Queue[_QueueItem] = asyncio.Queue(maxsize=max(1, queue_maxsize))
    producer = asyncio.create_task(_produce_chunks(aiter, queue))
    watcher = asyncio.create_task(_watch_disconnect(is_disconnected, producer, queue, poll_interval_s))
    try:
        while True:
            item = await queue.get()
            if item is _EOF:
                break
            if item is _DISCONNECTED:
                raise asyncio.CancelledError("Client disconnesso durante lo stream upstream")
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, bytes):
                yield item
    finally:
        await _shutdown_tasks(watcher, producer)
