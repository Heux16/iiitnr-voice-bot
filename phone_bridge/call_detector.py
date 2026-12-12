"""
call_detector.py — Watches Windows Phone Link via UI Automation for incoming/active/ended calls.

IMPORTANT Windows COM threading rule:
  Windows UI Automation (`pywinauto` / `comtypes`) requires all calls to run on a single
  STA-initialized thread (`CoInitialize()`). Calling `Desktop(backend='uia')` from arbitrary
  `asyncio.to_thread` worker threads deadlocks after `pywinauto` initializes COM on the main
  thread. Therefore `PhoneLinkDetector` owns a dedicated 1-worker STA thread (`_executor`)
  and imports `pywinauto` ONLY inside that worker thread.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import io
import logging
import re
import subprocess
import time
from dataclasses import dataclass

LOGGER = logging.getLogger(__name__)

PHONE_LINK_PROCESSES = ("PhoneExperienceHost.exe", "PhoneLink.exe", "YourPhone.exe")
TOAST_TITLES = ("New notification", "Incoming call")

_ACCEPT_IDS = {"AcceptCallButton", "AnswerButton", "AcceptButton", "MiniAcceptButton", "VerbButton"}
_END_IDS = {"MiniEndButton", "EndCallButton", "HangUpButton", "EndButton"}
_ACTIVE_MARKERS = {"TransferButton", "MiniMuteButton", "MiniHoldButton", "MiniEndButton"}

_ACCEPT_TEXT_RE = re.compile(r"^(accept|answer|pick ?up|स्वीकार|उत्तर)", re.IGNORECASE)
_DECLINE_TEXT_RE = re.compile(r"^(decline|reject|ignore|dismiss|अस्वीकार)", re.IGNORECASE)
_END_TEXT_RE = re.compile(r"(end call|hang ?up|^end$|कॉल समाप्त)", re.IGNORECASE)


@dataclass
class DetectorSnapshot:
    state: str  # "not_running" | "idle" | "ringing" | "in_call"
    caller_label: str = ""
    has_accept: bool = False
    has_end: bool = False
    scan_ms: float = 0.0


def _phone_link_pids() -> set[int]:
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


def _is_main_dashboard(win) -> bool:
    """True when this Phone Link window is the main dashboard (not the compact call popup)."""
    try:
        for child in win.descendants(control_type="Pane", depth=4):
            aid = getattr(child.element_info, "automation_id", "") or ""
            if aid in ("NotificationsListScrollHost", "PaneRoot"):
                return True
    except Exception:
        pass
    return False


def _press_button(button) -> bool:
    try:
        button.invoke()
        return True
    except Exception:
        try:
            button.click_input()
            return True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed to press Phone Link button: %s", exc)
            return False


class PhoneLinkDetector:
    """Thread-safe STA UIA watcher for Phone Link's call popup and incoming call toasts."""

    def __init__(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="phonelink-uia"
        )
        self._desktop_cls = None
        self._last_accept_btn = None
        self._last_end_btn = None

    def _ensure_uia_on_worker(self) -> None:
        if self._desktop_cls is not None:
            return
        try:
            import comtypes

            comtypes.CoInitialize()
        except Exception:
            pass
        from pywinauto import Desktop

        self._desktop_cls = Desktop

    def _scan_on_worker(self) -> DetectorSnapshot:
        self._ensure_uia_on_worker()
        t0 = time.perf_counter()
        self._last_accept_btn = None
        self._last_end_btn = None

        pids = _phone_link_pids()
        if not pids:
            return DetectorSnapshot(state="not_running")

        snap = DetectorSnapshot(state="idle")
        try:
            windows = self._desktop_cls(backend="uia").windows()
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("UIA desktop scan error: %s", exc)
            return snap

        for win in windows:
            try:
                title = win.window_text() or ""
                pid = win.process_id()
                is_pl = pid in pids
                is_toast = any(t.lower() in title.lower() for t in TOAST_TITLES)
                if not is_pl and not is_toast:
                    continue

                if is_pl and _is_main_dashboard(win):
                    continue

                buttons = win.descendants(control_type="Button")
                saw_active_marker = False
                for btn in buttons:
                    info = btn.element_info
                    aid = (info.automation_id or "").strip()
                    name = (info.name or "").strip()

                    if aid in _ACTIVE_MARKERS:
                        saw_active_marker = True

                    if self._last_accept_btn is None and (
                        (aid in _ACCEPT_IDS and not _DECLINE_TEXT_RE.search(name))
                        or (name and _ACCEPT_TEXT_RE.search(name) and not _DECLINE_TEXT_RE.search(name))
                    ):
                        self._last_accept_btn = btn

                    if self._last_end_btn is None and (
                        aid in _END_IDS
                        or (name and _END_TEXT_RE.search(name) and not _DECLINE_TEXT_RE.search(name))
                    ):
                        self._last_end_btn = btn

                if saw_active_marker or self._last_end_btn is not None or self._last_accept_btn is not None:
                    try:
                        for txt in win.descendants(control_type="Text"):
                            t = (txt.window_text() or "").strip()
                            if t and t not in (
                                "Call on PC",
                                "Phone Link",
                                "Mute",
                                "Keypad",
                                "Hold",
                                "End",
                                "Transfer to phone",
                            ):
                                snap.caller_label = t
                                break
                    except Exception:
                        pass
                    snap.has_accept = self._last_accept_btn is not None
                    snap.has_end = self._last_end_btn is not None
                    if self._last_accept_btn is not None:
                        snap.state = "ringing"
                    else:
                        snap.state = "in_call"
                    break
            except Exception:  # noqa: BLE001
                continue

        snap.scan_ms = (time.perf_counter() - t0) * 1000.0
        return snap

    def _accept_on_worker(self) -> bool:
        if self._last_accept_btn is None:
            self._scan_on_worker()
        if self._last_accept_btn is None:
            return False
        ok = _press_button(self._last_accept_btn)
        if ok:
            LOGGER.info("Accepted incoming Phone Link call")
        return ok

    def _hang_up_on_worker(self) -> bool:
        if self._last_end_btn is None:
            self._scan_on_worker()
        if self._last_end_btn is None:
            return False
        ok = _press_button(self._last_end_btn)
        if ok:
            LOGGER.info("Hung up active Phone Link call")
        return ok

    def poll(self) -> DetectorSnapshot:
        return self._executor.submit(self._scan_on_worker).result(timeout=10.0)

    def accept_call(self) -> bool:
        return self._executor.submit(self._accept_on_worker).result(timeout=10.0)

    def hang_up(self) -> bool:
        return self._executor.submit(self._hang_up_on_worker).result(timeout=10.0)

    async def poll_async(self) -> DetectorSnapshot:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._scan_on_worker)

    async def accept_async(self) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._accept_on_worker)

    async def hang_up_async(self) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._hang_up_on_worker)

    def close(self) -> None:
        self._executor.shutdown(wait=False)
