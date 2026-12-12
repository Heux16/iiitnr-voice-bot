"""
Phase 0 probe: can the laptop SEE, ACCEPT and END Phone Link calls by itself?

This is the PC-side fallback for auto-answer (the OnePlus/Google dialer has no
"always auto-answer" switch). It uses Windows UI Automation (pywinauto) to read Phone Link's
call window and click its buttons - nothing is installed on the phone.

Usage (Phone Link must be open and connected to the phone):

  # 1) While a call is RINGING (and again while it is ACTIVE), dump the UI so we learn the
  #    exact button names on your Windows build / language:
  python -m phone_bridge.tools.phonelink_probe dump

  # 2) Watch call state changes live (idle -> ringing -> in_call -> idle):
  python -m phone_bridge.tools.phonelink_probe watch

  # 3) Same, and auto-accept incoming calls after 2 seconds of ringing:
  python -m phone_bridge.tools.phonelink_probe watch --auto-accept --delay 2

  # 4) Hang up the active call from the laptop:
  python -m phone_bridge.tools.phonelink_probe hangup

If accept/hang-up buttons are not recognised, run `dump`, look at the Button names, and pass
custom patterns, e.g.  --accept-pattern "Accept|Answer"  --end-pattern "End call".
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

try:
    from pywinauto import Desktop
except ImportError:  # pragma: no cover
    sys.exit("pywinauto is not installed. Run:  pip install -r phone_bridge/requirements.txt")

PHONE_LINK_PROCESSES = ("PhoneExperienceHost.exe", "PhoneLink.exe", "YourPhone.exe")
# Toasts for incoming calls can be hosted by the shell when Phone Link is minimised.
TOAST_TITLES = ("New notification", "Incoming call")

DEFAULT_ACCEPT = r"^(accept|answer|pick ?up|स्वीकार|उत्तर)"
DEFAULT_DECLINE = r"^(decline|reject|अस्वीकार)"
DEFAULT_END = r"(end call|hang ?up|^end$|कॉल समाप्त)"


@dataclass
class CallSnapshot:
    state: str  # "idle" | "ringing" | "in_call" | "not_running"
    accept: object | None = None
    end: object | None = None
    buttons: list[str] = field(default_factory=list)
    windows: list[str] = field(default_factory=list)
    scan_ms: float = 0.0


def phone_link_pids() -> set[int]:
    pids: set[int] = set()
    for image in PHONE_LINK_PROCESSES:
        out = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {image}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        for row in csv.reader(io.StringIO(out)):
            if len(row) >= 2 and row[1].isdigit():
                pids.add(int(row[1]))
    return pids


def candidate_windows(pids: set[int]):
    for win in Desktop(backend="uia").windows():
        try:
            title = win.window_text()
            if win.process_id() in pids or any(t.lower() in title.lower() for t in TOAST_TITLES):
                yield win
        except Exception:  # noqa: BLE001 - windows can vanish mid-scan
            continue


def snapshot(accept_re: re.Pattern, decline_re: re.Pattern, end_re: re.Pattern) -> CallSnapshot:
    started = time.perf_counter()
    pids = phone_link_pids()
    if not pids:
        return CallSnapshot(state="not_running")

    snap = CallSnapshot(state="idle")
    for win in candidate_windows(pids):
        try:
            snap.windows.append(win.window_text() or "<untitled>")
            for btn in win.descendants(control_type="Button"):
                name = (btn.window_text() or "").strip()
                if not name:
                    continue
                snap.buttons.append(name)
                if snap.accept is None and accept_re.search(name):
                    snap.accept = btn
                elif snap.end is None and (end_re.search(name) and not decline_re.search(name)):
                    snap.end = btn
        except Exception:  # noqa: BLE001
            continue

    if snap.accept is not None:
        snap.state = "ringing"
    elif snap.end is not None:
        snap.state = "in_call"
    snap.scan_ms = (time.perf_counter() - started) * 1000
    return snap


def press(button) -> bool:
    """Invoke a UIA button; fall back to a real mouse click if Invoke is not supported."""
    try:
        button.invoke()
        return True
    except Exception:  # noqa: BLE001
        try:
            button.click_input()
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[X] Could not press '{button.window_text()}': {exc}")
            return False


def _print_tree(element, depth: int, max_depth: int) -> None:
    if depth > max_depth:
        return
    try:
        info = element.element_info
        name = (info.name or "").replace("\n", " ")[:70]
        print(f"{'  ' * depth}- [{info.control_type}] '{name}'  id='{info.automation_id}'")
        for child in element.children():
            _print_tree(child, depth + 1, max_depth)
    except Exception:  # noqa: BLE001
        pass


def cmd_dump(max_depth: int) -> int:
    pids = phone_link_pids()
    if not pids:
        print("[X] Phone Link is not running. Open Phone Link and connect your phone first.")
        return 1
    print(f"[i] Phone Link process ids: {sorted(pids)}")
    found = False
    for win in candidate_windows(pids):
        found = True
        print("=" * 78)
        print(f"WINDOW: '{win.window_text()}'  pid={win.process_id()}")
        print("=" * 78)
        _print_tree(win, 0, max_depth)
    if not found:
        print("[!] No visible Phone Link window. Restore the Phone Link window (not minimised to tray).")
    return 0


def cmd_watch(args, accept_re, decline_re, end_re) -> int:
    print("[i] Watching Phone Link call state. Ctrl+C to stop.")
    last_state = None
    ringing_since = None
    accepted_this_ring = False
    try:
        while True:
            snap = snapshot(accept_re, decline_re, end_re)
            if snap.state != last_state:
                stamp = datetime.now().strftime("%H:%M:%S")
                print(f"{stamp}  state={snap.state:<11} scan={snap.scan_ms:5.0f} ms  windows={snap.windows}")
                if args.verbose:
                    print(f"          buttons={snap.buttons}")
                last_state = snap.state
                ringing_since = time.monotonic() if snap.state == "ringing" else None
                accepted_this_ring = False

            if (
                args.auto_accept
                and snap.state == "ringing"
                and not accepted_this_ring
                and ringing_since is not None
                and time.monotonic() - ringing_since >= args.delay
            ):
                name = snap.accept.window_text()
                if press(snap.accept):
                    print(f"          -> pressed '{name}' (auto-accept)")
                accepted_this_ring = True

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[i] Stopped.")
    return 0


def cmd_hangup(accept_re, decline_re, end_re) -> int:
    snap = snapshot(accept_re, decline_re, end_re)
    if snap.state != "in_call":
        print(f"[X] No active call found (state={snap.state}). Buttons seen: {snap.buttons}")
        return 1
    name = snap.end.window_text()
    if press(snap.end):
        print(f"[OK] Pressed '{name}'.")
        return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--accept-pattern", default=DEFAULT_ACCEPT)
    parser.add_argument("--decline-pattern", default=DEFAULT_DECLINE)
    parser.add_argument("--end-pattern", default=DEFAULT_END)
    sub = parser.add_subparsers(dest="cmd", required=True)

    dump = sub.add_parser("dump", help="print the Phone Link UI tree")
    dump.add_argument("--depth", type=int, default=12)

    watch = sub.add_parser("watch", help="print call state changes")
    watch.add_argument("--auto-accept", action="store_true")
    watch.add_argument("--delay", type=float, default=2.0, help="seconds of ringing before auto-accept")
    watch.add_argument("--interval", type=float, default=0.4, help="poll interval in seconds")
    watch.add_argument("--verbose", action="store_true", help="print all button names on each change")

    sub.add_parser("hangup", help="end the active call")

    args = parser.parse_args()
    flags = re.IGNORECASE
    accept_re = re.compile(args.accept_pattern, flags)
    decline_re = re.compile(args.decline_pattern, flags)
    end_re = re.compile(args.end_pattern, flags)

    if args.cmd == "dump":
        return cmd_dump(args.depth)
    if args.cmd == "watch":
        return cmd_watch(args, accept_re, decline_re, end_re)
    return cmd_hangup(accept_re, decline_re, end_re)


if __name__ == "__main__":
    raise SystemExit(main())
