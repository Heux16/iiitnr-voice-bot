"""
List every audio device the phone bridge could use, and check the Phase 0 prerequisites.

Usage (from the uajy-academic-rag-chatbot folder):
    python -m phone_bridge.tools.list_devices
    python -m phone_bridge.tools.list_devices --all      # also show MME / DirectSound / WDM-KS duplicates

What it tells you:
  * Whether VB-Audio virtual cables are installed (the free software "cables").
  * Which devices are WASAPI (the API the bridge uses) with their native sample rates.
  * Whether WASAPI loopback capture is available (lets you get away with ONE virtual cable).
"""
from __future__ import annotations

import argparse
import sys

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - guidance for first-time setup
    sys.exit("sounddevice is not installed. Run:  pip install -r phone_bridge/requirements.txt")

CABLE_HINTS = ("cable", "vb-audio", "voicemeeter")


def _is_cable(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in CABLE_HINTS)


def _loopback_devices() -> list[str] | None:
    """Return WASAPI loopback device names via PyAudioWPatch, or None if it isn't installed."""
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
    except ImportError:
        return None
    pa = pyaudio.PyAudio()
    try:
        return [
            f"{dev['name']}  ({int(dev['defaultSampleRate'])} Hz, {dev['maxInputChannels']} ch)"
            for dev in pa.get_loopback_device_info_generator()
        ]
    finally:
        pa.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="show devices from every host API, not just WASAPI")
    args = parser.parse_args()

    hostapis = sd.query_hostapis()
    wasapi_index = next((i for i, h in enumerate(hostapis) if "WASAPI" in h["name"]), None)

    print("=" * 78)
    print("AUDIO DEVICES" + ("" if args.all else "  (WASAPI only; use --all for everything)"))
    print("=" * 78)
    print(f"{'idx':>4}  {'dir':<6} {'rate':>6}  {'api':<12} name")
    print("-" * 78)

    cable_inputs: list[str] = []
    cable_outputs: list[str] = []
    for idx, dev in enumerate(sd.query_devices()):
        api_name = hostapis[dev["hostapi"]]["name"]
        if not args.all and dev["hostapi"] != wasapi_index:
            continue
        direction = []
        if dev["max_input_channels"] > 0:
            direction.append("IN")
        if dev["max_output_channels"] > 0:
            direction.append("OUT")
        flag = "  <-- virtual cable" if _is_cable(dev["name"]) else ""
        print(
            f"{idx:>4}  {'/'.join(direction):<6} {int(dev['default_samplerate']):>6}  "
            f"{api_name.replace('Windows ', ''):<12} {dev['name']}{flag}"
        )
        if _is_cable(dev["name"]) and dev["hostapi"] == wasapi_index:
            if dev["max_input_channels"] > 0:
                cable_inputs.append(dev["name"])
            if dev["max_output_channels"] > 0:
                cable_outputs.append(dev["name"])

    print()
    print("=" * 78)
    print("PHASE 0 CHECKS")
    print("=" * 78)
    try:
        default_in, default_out = sd.default.device
        print(f"Default input : {sd.query_devices(default_in)['name'] if default_in >= 0 else '-'}")
        print(f"Default output: {sd.query_devices(default_out)['name'] if default_out >= 0 else '-'}")
    except Exception:  # noqa: BLE001 - informational only
        pass

    n_cables = min(len(cable_inputs), len(cable_outputs))
    if n_cables == 0:
        print("[X] No VB-Audio virtual cable found.")
        print("    Install the FREE 'VB-CABLE' driver: https://vb-audio.com/Cable/  (reboot afterwards)")
    else:
        print(f"[OK] Virtual cable pairs found: {n_cables}")
        print(f"     playback side (bridge/Phone Link writes): {', '.join(cable_outputs)}")
        print(f"     recording side (bridge/Phone Link reads): {', '.join(cable_inputs)}")

    loopbacks = _loopback_devices()
    if loopbacks is None:
        print("[!] PyAudioWPatch not installed -> loopback mode unavailable (pip install PyAudioWPatch)")
    else:
        print(f"[OK] WASAPI loopback available on {len(loopbacks)} output device(s):")
        for name in loopbacks:
            print(f"     - {name}")

    print()
    if n_cables >= 2:
        print("Recommended routing: TWO-CABLE mode")
        print("  Phone Link speaker -> 'CABLE Input'   | bridge records 'CABLE Output'")
        print("  bridge plays TTS   -> 'CABLE-A Input' | Phone Link mic = 'CABLE-A Output'")
    elif n_cables == 1:
        print("Recommended routing: ONE-CABLE + LOOPBACK mode (100% free)")
        print("  Phone Link speaker -> a spare playback device (e.g. the monitor's HDMI audio),")
        print("                        bridge captures it with WASAPI loopback")
        print("  bridge plays TTS   -> 'CABLE Input'   | Phone Link mic = 'CABLE Output'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
