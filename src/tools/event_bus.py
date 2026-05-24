"""
EventBus — простой in-process pub/sub для трассировки шагов агентов.
Используется FastAPI WebSocket-эндпоинтом для трансляции событий в UI.
"""
import asyncio
import json
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List


class EventBus:
    """In-memory шина событий с подписчиками-asyncio.Queue."""

    def __init__(self, history_size: int = 1000):
        self._subscribers: List[asyncio.Queue] = []
        self._history: deque = deque(maxlen=history_size)
        self._loop: asyncio.AbstractEventLoop = None

    def set_loop(self, loop):
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.append(q)
        for ev in list(self._history):
            try:
                q.put_nowait(ev)
            except Exception:
                pass
        return q

    def unsubscribe(self, q: asyncio.Queue):
        if q in self._subscribers:
            self._subscribers.remove(q)

    def publish(self, event_name: str, data: Dict[str, Any] = None):
        """
        Можно вызывать из синхронного и асинхронного кода.
        В синхронном коде из threadpool — публикация будет постфактум при следующем
        обращении из event loop, но история сохраняется сразу.
        """
        ev = {
            'event': event_name,
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'data': data or {},
        }
        self._history.append(ev)

        if self._loop is None:
            return

        try:
            asyncio.run_coroutine_threadsafe(self._dispatch(ev), self._loop)
        except Exception:
            pass

    async def _dispatch(self, ev: Dict):
        for q in list(self._subscribers):
            try:
                q.put_nowait(ev)
            except Exception:
                pass

    def history(self, limit: int = None) -> List[Dict]:
        items = list(self._history)
        return items[-limit:] if limit else items

    def clear(self):
        self._history.clear()


bus = EventBus()


def publish(event_name: str, **data):
    bus.publish(event_name, data)
