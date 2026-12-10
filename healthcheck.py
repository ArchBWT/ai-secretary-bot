"""Docker healthcheck verifying the Telegram polling loop heartbeat."""
import time

from storage import data_root


def check(now=None):
    current = time.time() if now is None else now
    try:
        age = current - (data_root() / 'poll-heartbeat').stat().st_mtime
    except OSError:
        return False
    return -60 <= age <= 180


if __name__ == '__main__':
    raise SystemExit(0 if check() else 1)
