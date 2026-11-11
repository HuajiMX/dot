"""domain: 规则与算法，全部纯函数（D1/D2）。

不 import astrbot/asyncpg/redis/httpx；不调用 time/datetime.now/random/os.getenv。
时间与随机由调用方传入。不写日志、不计数、不抛业务异常，只返回结果值。
"""
from dot.domain.delay import attach, is_question, post_gen_wait_ms

__all__ = ["attach", "is_question", "post_gen_wait_ms"]
