"""دکوریتور retry با backoff نمایی برای خطاهای موقت شبکه."""
from __future__ import annotations

import random
import time
from functools import wraps
from typing import Callable, TypeVar

from utils.logging_setup import get_logger

logger = get_logger("retry")

T = TypeVar("T")


class RetryableError(Exception):
    """خطایی که باید دوباره تلاش شود (timeout، connection error، 429، 500 و مشابه)."""


def retry_with_backoff(
    retry_count: int = 3,
    base_seconds: float = 2.0,
    retry_exceptions: tuple[type[BaseException], ...] = (RetryableError,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """در صورت بروز یکی از ``retry_exceptions``، تابع را با تأخیر نمایی دوباره اجرا می‌کند."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exc: BaseException | None = None
            for attempt in range(1, retry_count + 1):
                try:
                    return func(*args, **kwargs)
                except retry_exceptions as exc:  # noqa: PERF203
                    last_exc = exc
                    if attempt >= retry_count:
                        break
                    delay = base_seconds * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    logger.warning(
                        "تلاش %s/%s برای %s ناموفق بود (%s). تلاش مجدد پس از %.1f ثانیه.",
                        attempt, retry_count, func.__name__, exc, delay,
                    )
                    time.sleep(delay)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator


def random_delay(min_seconds: float, max_seconds: float) -> None:
    """قبل از هر درخواست، تأخیر تصادفی و منطقی ایجاد می‌کند تا فشار روی سرور کم شود."""
    if max_seconds <= 0:
        return
    low = min(min_seconds, max_seconds)
    high = max(min_seconds, max_seconds)
    time.sleep(random.uniform(low, high))
