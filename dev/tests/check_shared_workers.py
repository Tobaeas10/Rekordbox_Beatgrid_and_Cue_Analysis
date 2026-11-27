"""Checks lib/adaptive_workers sharing (wip30): one controller and one warm process pool across the steps of a launcher run. Run: python dev/tests/check_shared_workers.py"""

import _bootstrap
import os
from lib import adaptive_workers as A


def pid(_):
    return os.getpid()


if __name__ == "__main__":
    # sharing off: independent objects, stop() really stops
    c1, c2 = A.get_controller(2), A.get_controller(2)
    assert c1 is not c2
    with A.pool(2) as e1:
        p1 = {e1.submit(pid, 0).result()}
    with A.pool(2) as e2:
        assert e2 is not e1
    # sharing on
    A.enable_sharing()
    a = A.get_controller(None)
    a.workers = 3
    a.last_change = a.last_decision = __import__("time").time()
    b = A.get_controller(None)
    assert a is b and b.workers == 3, "same controller, worker count kept"
    assert b.last_decision < __import__("time").time() - 4, "begin_step allows an immediate decision"
    b.stop()
    assert not b.stop_event.is_set(), "stop() is a no-op while shared"
    with A.pool(2) as x:
        first = x.submit(pid, 0).result()
    with A.pool(2) as y:
        assert y is x and first in x._processes and y.submit(pid, 0).result() in x._processes, "same warm worker processes serve the next step"
    try:
        with A.pool(2):
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    with A.pool(2) as z:
        assert z is not x, "pool discarded after an interrupt"
    A.release_pool()
    with A.pool(2) as w:
        assert w is not z
    A.shutdown_sharing()
    assert a.stop_event.is_set() and not A._SHARING
    print("shared workers checks OK")
