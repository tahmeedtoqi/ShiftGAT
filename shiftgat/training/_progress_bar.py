from shiftgat.common import *


def _progress_bar(current, total, width=20):
    """Return a compact ASCII progress bar string."""
    filled = int(width * current / max(total, 1))
    bar = '█' * filled + '░' * (width - filled)
    pct = 100 * current / max(total, 1)
    return f"{bar} {pct:5.1f}%"
