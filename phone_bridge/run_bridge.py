"""
run_bridge.py — Main runner for the Option A Phone Bridge (OnePlus 13R -> Phone Link -> AI).

Start TTS (:8000) and STT (:8001) first, then run from `uajy-academic-rag-chatbot/`:
    python -m phone_bridge.run_bridge

Useful flags:
    --manual               Press Enter to start/end a call (skip Phone Link UI polling)
    --no-auto-accept       Don't auto-click Accept; you (or MacroDroid) answer the call
    --no-auto-hangup       Don't click End call automatically
    --in-device "Speakers" Override caller capture device
    --no-loopback          Use a recording device (Mode A: 2 virtual cables) instead of loopback
    --out-device "CABLE Input"
    --once                 Handle a single call and exit
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import uuid

import requests

from app.voice_pipeline import VoicePipeline
from phone_bridge.audio_in import AudioCapture
from phone_bridge.audio_out import AudioPlayer
from phone_bridge.call_controller import CallController
from phone_bridge.call_detector import PhoneLinkDetector
from phone_bridge.config import BridgeConfig
from phone_bridge.tts_client import TtsClient

LOGGER = logging.getLogger("phone_bridge")


def _check_services(cfg: BridgeConfig) -> bool:
    ok = True
    try:
        r = requests.get(cfg.stt_health_url, timeout=4)
        r.raise_for_status()
        LOGGER.info("[OK] STT service ready: %s", r.json())
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("[X] STT service unreachable at %s (%s)", cfg.stt_health_url, exc)
        LOGGER.error("    Start it in minor1 env: cd STT\\stt-service && python run.py")
        ok = False

    try:
        r = requests.get(f"{cfg.tts_url.rstrip('/')}/health", timeout=4)
        r.raise_for_status()
        LOGGER.info("[OK] TTS service ready: %s", r.json())
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("[X] TTS service unreachable at %s (%s)", cfg.tts_url, exc)
        LOGGER.error("    Start it in minor1 env: cd TTS && python tts_server.py")
        ok = False
    return ok


async def _run_manual_loop(
    cfg: BridgeConfig,
    pipeline: VoicePipeline,
    capture: AudioCapture,
    player: AudioPlayer,
    tts: TtsClient,
    once: bool,
) -> None:
    while True:
        print("\n[MANUAL] Press ENTER when a call is active (or type 'q' + ENTER to quit)...")
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line or line.strip().lower() in ("q", "quit", "exit"):
            break

        stop_event = asyncio.Event()
        call_id = uuid.uuid4().hex[:8]
        controller = CallController(cfg, pipeline, capture, player, tts)

        async def _wait_end() -> None:
            print("[MANUAL] Call running! Press ENTER again when the call ends...")
            await asyncio.to_thread(sys.stdin.readline)
            stop_event.set()

        waiter = asyncio.create_task(_wait_end())
        try:
            await controller.run_call(call_id, stop_event, caller_label="manual")
        finally:
            waiter.cancel()
        if once:
            break


async def _run_phonelink_loop(
    cfg: BridgeConfig,
    pipeline: VoicePipeline,
    capture: AudioCapture,
    player: AudioPlayer,
    tts: TtsClient,
    once: bool,
) -> None:
    detector = PhoneLinkDetector()
    print("\n[READY] Listening for calls on Windows Phone Link... (Ctrl+C to stop)")
    ringing_since: float | None = None
    accepted_this_ring = False
    last_logged_state: str | None = None

    try:
        while True:
            snap = await detector.poll_async()
            if snap.state != last_logged_state:
                LOGGER.info(
                    "Phone Link state: %s (caller=%s, scan=%.0fms)",
                    snap.state,
                    snap.caller_label or "-",
                    snap.scan_ms,
                )
                last_logged_state = snap.state

            if snap.state == "ringing":
                if ringing_since is None:
                    ringing_since = time.monotonic()
                    accepted_this_ring = False
                if (
                    cfg.auto_accept
                    and not accepted_this_ring
                    and time.monotonic() - ringing_since >= cfg.auto_accept_delay_s
                ):
                    accepted_this_ring = True
                    await detector.accept_async()
                await asyncio.sleep(cfg.detector_poll_s)
                continue

            ringing_since = None
            accepted_this_ring = False

            if snap.state == "in_call":
                call_id = uuid.uuid4().hex[:8]
                stop_event = asyncio.Event()

                def _request_hangup() -> None:
                    if cfg.auto_hangup:
                        asyncio.get_running_loop().create_task(detector.hang_up_async())

                controller = CallController(
                    cfg,
                    pipeline,
                    capture,
                    player,
                    tts,
                    on_request_hangup=_request_hangup,
                )

                async def _watch_hangup() -> None:
                    non_call_streak = 0
                    while not stop_event.is_set():
                        await asyncio.sleep(cfg.detector_poll_s)
                        cur = await detector.poll_async()
                        if cur.state != "in_call":
                            non_call_streak += 1
                            if non_call_streak >= 3:
                                LOGGER.info("[%s] Phone Link call ended remotely", call_id)
                                stop_event.set()
                                return
                        else:
                            non_call_streak = 0

                watcher = asyncio.create_task(_watch_hangup())
                try:
                    await controller.run_call(call_id, stop_event, caller_label=snap.caller_label)
                finally:
                    stop_event.set()
                    watcher.cancel()
                last_logged_state = None
                if once:
                    break
                await asyncio.sleep(1.0)
                continue

            await asyncio.sleep(cfg.detector_poll_s)
    finally:
        detector.close()


async def async_main(args: argparse.Namespace) -> int:
    cfg = BridgeConfig(
        input_device=args.in_device,
        input_use_loopback=not args.no_loopback,
        output_device=args.out_device,
        auto_accept=not args.no_auto_accept,
        auto_hangup=not args.no_auto_hangup,
        record_calls_wav=not args.no_wav,
    )

    if not _check_services(cfg):
        return 1

    LOGGER.info("Warming up RAG index & Gemini client...")
    pipeline = VoicePipeline()
    await asyncio.to_thread(pipeline.warm_up)
    LOGGER.info("[OK] RAG index ready (%d chunks)", pipeline.retriever.total_chunks)

    tts = TtsClient(cfg.tts_url, voice=cfg.tts_voice, timeout_s=cfg.tts_timeout_s)
    LOGGER.info("Pre-synthesizing fixed call phrases & filler variations...")
    phrases = {
        "greeting": cfg.greeting_text,
        "quick_hello_hi": cfg.quick_hello_reply_hindi,
        "quick_hello_en": cfg.quick_hello_reply_english,
        "quick_hello_cg": cfg.quick_hello_reply_chhattisgarhi,
        "lang_switch_hi": cfg.lang_switch_reply_hindi,
        "lang_switch_en": cfg.lang_switch_reply_english,
        "lang_switch_cg": cfg.lang_switch_reply_chhattisgarhi,
        "low_conf_retry_hi": cfg.low_conf_retry_hindi,
        "low_conf_retry_en": cfg.low_conf_retry_english,
        "low_conf_retry_cg": cfg.low_conf_retry_chhattisgarhi,
        "escalation_hi": cfg.escalation_reply_hindi,
        "escalation_en": cfg.escalation_reply_english,
        "escalation_cg": cfg.escalation_reply_chhattisgarhi,
        "reprompt": cfg.reprompt_text,
        "goodbye": cfg.goodbye_text,
        "max_duration": cfg.max_duration_text,
        "error": cfg.error_text,
    }
    for i, text in enumerate(cfg.filler_phrases_hindi, 1):
        phrases[f"filler_hi_{i}"] = text
    for i, text in enumerate(cfg.filler_phrases_english, 1):
        phrases[f"filler_en_{i}"] = text
    for i, text in enumerate(cfg.filler_phrases_chhattisgarhi, 1):
        phrases[f"filler_cg_{i}"] = text
    await tts.warm_phrases(phrases)

    loop = asyncio.get_running_loop()
    capture = AudioCapture(
        cfg.input_device,
        use_loopback=cfg.input_use_loopback,
        dst_rate=cfg.stt_sample_rate,
        frame_samples=cfg.stt_frame_samples,
        gain=cfg.input_gain,
    )
    player = AudioPlayer(cfg.output_device, gain=cfg.output_gain)

    try:
        capture.start(loop)
        player.start(loop)
        if args.manual:
            await _run_manual_loop(cfg, pipeline, capture, player, tts, once=args.once)
        else:
            await _run_phonelink_loop(cfg, pipeline, capture, player, tts, once=args.once)
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
    finally:
        capture.stop()
        player.stop()
        tts.close()
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    defaults = BridgeConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-device", default=defaults.input_device, help="caller audio capture device substring")
    parser.add_argument("--no-loopback", action="store_true", help="use direct WASAPI input (2-cable mode)")
    parser.add_argument("--out-device", default=defaults.output_device, help="agent playback device substring")
    parser.add_argument("--manual", action="store_true", help="press Enter to start/end calls instead of Phone Link UI")
    parser.add_argument("--no-auto-accept", action="store_true", help="do not auto-click Accept in Phone Link")
    parser.add_argument("--no-auto-hangup", action="store_true", help="do not auto-click End in Phone Link")
    parser.add_argument("--no-wav", action="store_true", help="do not save per-call caller WAV logs")
    parser.add_argument("--once", action="store_true", help="handle one call and exit")
    args = parser.parse_args()
    try:
        return asyncio.run(async_main(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
