"""Hold a Windows power request (system + display required) so idle sleep / Modern Standby
does not suspend the run.  Changes no power settings; the request disappears when this
process exits.  Exits on its own at the given deadline (default 2026-11-10 06:15).
    python src/keepawake.py [YYYY-MM-DDTHH:MM]
"""
import ctypes, time, sys, datetime
ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
end = datetime.datetime.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else "2026-11-10T06:15")
k = ctypes.windll.kernel32
while datetime.datetime.now() < end:
    k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    time.sleep(30)
k.SetThreadExecutionState(ES_CONTINUOUS)
print("keepawake released at", datetime.datetime.now(), flush=True)
