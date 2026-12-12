# Phase 0: Test Call Guide (costs nothing)

Goal: prove, in about an hour, that your **OnePlus 13R → Bluetooth → Phone Link → laptop** path can carry a two-way call to and from the voice agent. Everything here is free software. **No cables or hardware to buy.**

> "Cable" below means **VB-CABLE**, a free _virtual_ audio driver. It shows up in Windows as an extra speaker and microphone. Audio played into `CABLE Input` comes out of `CABLE Output`.

All commands run from `uajy-academic-rag-chatbot\` in the `uajy-rag` env:

```powershell
cd "D:\iiit nr\sem 5\New folder (2)\uajy-academic-rag-chatbot"
& "C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe" -m pip install -r phone_bridge\requirements.txt
```

(In the commands below, `python` means `C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe`.)

You need a **second phone** to act as the caller, e.g. a friend's or family member's.

---

## Step 1: Phone Link calls (5 min)

1. Laptop: open **Phone Link** → make sure your OnePlus 13R is connected → **Calls** tab → _Get started / Set up_. Allow Bluetooth pairing and the call-permission prompts on the phone.
2. Phone: Settings → Apps → **Link to Windows** → Battery → **Unrestricted**.
3. From the second phone, call your OnePlus number. Phone Link should pop up the call. **Accept it on the laptop.**
4. ✅ You hear the caller on the laptop speakers, and they hear you through the laptop mic.

If calls don't show up in Phone Link, turn Bluetooth off and on, remove the phone from Windows Bluetooth settings, and redo the Calls setup.

---

## Step 2: Install the free virtual cable(s) (5 min + reboot)

Pick **one** routing mode.

| Mode                           | Install                                                           | Notes                                                                                                                                    |
| ------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| **A. Two-cable (recommended)** | VB-CABLE **and** VB-CABLE A+B, from https://vb-audio.com/Cable/ | Cleanest; no audio from other apps leaks in. Donationware: free to use.                                                                  |
| **B. One-cable + loopback**    | Only VB-CABLE (free)                                              | The caller's voice plays on a spare output (your monitor's HDMI audio, **SA272U**), and the bridge "listens" to that output by loopback. |

Run each installer **as Administrator** (`VBCABLE_Setup_x64.exe`) and **reboot**. Then check:

```powershell
python -m phone_bridge.tools.list_devices
```

It should list the cable devices and tell you which mode to use.

---

## Step 3: Route Phone Link's audio (5 min)

Phone Link has no audio settings. It uses Windows' **Default Communication Device**, so we change that and leave the normal _Default Device_ alone, so YouTube, Zoom and so on stay on your speakers.

Press `Win + R` → `mmsys.cpl`.

**Mode A (two cables):**

| Tab       | Device           | Right-click →                           |
| --------- | ---------------- | --------------------------------------- |
| Playback  | `CABLE Input`    | **Set as Default Communication Device** |
| Recording | `CABLE-A Output` | **Set as Default Communication Device** |

**Mode B (one cable):**

| Tab       | Device                                     | Right-click →                                                                               |
| --------- | ------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Playback  | `SA272U G0 (NVIDIA High Definition Audio)` | **Set as Default Communication Device** (turn the monitor's volume down if it has speakers) |
| Recording | `CABLE Output`                             | **Set as Default Communication Device**                                                     |

Also try this, because it overrides the above per app: during a live call, open **Settings → System → Sound → Volume mixer**, find **Phone Link**, and set its Output and Input to the same devices.

Keep the **Realtek** speakers and mic as the plain _Default Device_ (green tick).

---

## Step 4: Two-way audio test (10 min) ⭐ the go/no-go test

Start the TTS server first if you want the test to speak Hindi instead of playing a chime:

```powershell
cd TTS; & "C:\Users\ASUS\anaconda3\envs\minor1\python.exe" tts_server.py
```

Call your OnePlus from the second phone, accept the call on the laptop, then run **one** of these:

```powershell
# Mode A
python -m phone_bridge.tools.cable_probe duplex --in-device "CABLE Output" --out-device "CABLE-A Input"
# Mode B
python -m phone_bridge.tools.cable_probe duplex --loopback "SA272U" --out-device "CABLE Input"
```

What happens:

1. The **caller hears** a Hindi greeting followed by a chime. ✅ This means laptop → caller works.
2. The **caller talks** for about 10 seconds; the level meter moves. ✅ This means caller → laptop works.
3. A WAV is saved in `logs\phone_probe\` with a report. Note the **`bandwidth`** line:
   - `WIDEBAND`: great, 16 kHz call audio.
   - `NARROWBAND`: it still works, but expect a bit lower STT accuracy (tuned in Phase 4).
1. Listen to the WAV. It should contain **only the caller**, not the greeting. If you hear the greeting, there's an echo; tell me.

You can also test each direction on its own:

```powershell
python -m phone_bridge.tools.cable_probe record --device "CABLE Output" --seconds 15
python -m phone_bridge.tools.cable_probe play --device "CABLE-A Input"
```

---

## Step 5: Auto-answer (15 min)

Try these in order and stop at the first one that works.

**5a. OxygenOS built-in:** Phone → Settings, or system Settings → search **"auto answer"**. If you find _Auto-answer when connected to Bluetooth/external audio device_, enable it, with a 2–3 s delay.

**5b. Laptop clicks "Accept":** no phone app needed.

```powershell
# while the call is RINGING, then again while it is ACTIVE:
python -m phone_bridge.tools.phonelink_probe dump > logs\phone_probe\phonelink_ui.txt
# live test:
python -m phone_bridge.tools.phonelink_probe watch --auto-accept --delay 2 --verbose
python -m phone_bridge.tools.phonelink_probe hangup
```

✅ The state goes `idle → ringing → in_call` and the call is accepted automatically. Send me `logs\phone_probe\phonelink_ui.txt` if the buttons aren't recognised.

**5c. MacroDroid (free, on the phone):** trigger _Call Incoming (any number)_ → action _Wait 2 s_ → action _Answer Call_. Give it the Phone permission and set battery to **Unrestricted**.

---

## Step 6: Report back

Send me:

1. Mode used (A or B), and whether Step 4 worked in both directions.
2. The `cable_probe` report (copy the block between the dashed lines).
3. Which auto-answer method worked (5a, 5b or 5c), plus `phonelink_ui.txt` if you used 5b.

| Result                                                  | Next step                                                                                      |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Step 4 works in both directions + any auto-answer works | ✅ **GO** to Phase 1 (build the bridge)                                                         |
| Step 4 works, no auto-answer                            | Still GO: we start with manual accept and fix auto-answer later                                |
| Caller → laptop silent                                  | Try the other mode (A ↔ B), try the Volume mixer override, then tell me                        |
| Laptop → caller silent                                  | Check the Recording tab: the Phone Link mic must be `CABLE-A Output` (A) or `CABLE Output` (B) |

### Before every session

Turn off your Bluetooth earbuds (OnePlus Buds 3, realme Buds Air7, GS510). They can grab the phone's call audio.
