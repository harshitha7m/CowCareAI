# Camera setup guide – CP PLUS CP-UNC-DA21PL3C-Y → laptop (no internet, no router)

```
 230 V socket ─[12 V adapter]─► camera DC jack
 Camera RJ45 ══ Cat6 cable ══ [USB-to-Ethernet adapter] ── laptop USB port
 Laptop Wi-Fi ··· farmer's phone hotspot (internet for Telegram; phones open the dashboard)
```

## Step 1 – Connect the hardware (camera unpowered while cabling)

1. Plug the **USB-to-Ethernet adapter** into a laptop USB port (blue USB 3.0 port if available). Wait ~30 s while
   Windows installs it automatically.
2. Plug one end of the **Cat6 cable** into the adapter, the other end into the **RJ45 socket on the camera's pigtail**
   (the short cable bundle on the camera).
3. Check the **12 V adapter**: label says **12 V DC, ≥ 1 A**, plug fits the camera's round DC socket. Never use the laptop
   charger (19–20 V). Plug the adapter into the camera DC socket, then into the wall.
4. Within ~1 minute: the adapter's (and camera socket's, if present) **link LEDs light/blink**; in a dark room the IR
   LEDs glow faintly red.

## Step 2 – Give the laptop's wired adapter a fixed address (PowerShell as Administrator, once)

Start menu → type *PowerShell* → right-click → **Run as administrator**:

```powershell
Get-NetAdapter | Format-Table Name, InterfaceDescription, Status
```

Find the USB adapter (description contains *USB* / *Realtek USB GbE*; Status *Up*). If its name is e.g. `Ethernet`:

```powershell
New-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress 192.168.1.10 -PrefixLength 24
```

No gateway is set on purpose – internet keeps using Wi-Fi (the hotspot). To undo later:
`Remove-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress 192.168.1.10 -Confirm:$false`.

## Step 3 – Find the camera

```powershell
cd D:\Desktop\Project_real
python tools\find_camera.py
```

It prints the camera's IP if it answers (ONVIF discovery, ping of the common factory address 192.168.1.108, ARP table).
If the camera is in a different subnet, set the laptop to an address in that subnet (Step 2 with e.g. `192.168.0.10`).

## Step 4 – First login in the browser (you type the password – never share it)

1. Open `http://<camera-ip>` in Chrome/Edge (e.g. `http://192.168.1.108`).
2. New CP PLUS cameras ask you to **initialise**: choose a strong admin password and write it down.
3. Settings to change (names can differ slightly between firmware versions):
   * **Camera → Video / Encode**: Main stream **H.264** (not H.265), 1920×1080, 25 fps. Sub stream **H.264**, 640×480 or D1.
   * **Camera → Audio** (or *Video → Audio*): **Enable** audio for the main stream; choose **PCM / 16 kHz** if offered,
     otherwise G.711A / 8 kHz.
   * **System → Account**: add a user **`cowcare`** with *live view* rights only and its own password (CowCareAI uses this,
     not the admin account).
   * **System → Time**: set the correct date/time (timestamps in recordings).

## Step 5 – Put the stream addresses in `.env`

Open `D:\Desktop\Project_real\.env` in VS Code and add (replace the password and IP):

```
CCTV_RTSP_MAIN_URL=rtsp://cowcare:YOUR_PASSWORD@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0
CCTV_RTSP_SUB_URL=rtsp://cowcare:YOUR_PASSWORD@192.168.1.108:554/cam/realmonitor?channel=1&subtype=1
```

`.env` is never committed or sent to the browser. If the password contains `@ : / ? #`, avoid those characters
(they break URLs).

## Step 6 – Check video and microphone, then run CowCareAI on a real clip

```powershell
python tools\camera_check.py             # streams, snapshot, 15 s recording, microphone level
python tools\camera_check.py --analyze   # + 30 s clip analysed by all four models (appears in the dashboard)
```

The microphone test only passes if the recording is not silent – speak or clap near the camera during the 15 s.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| No link LED | cable not seated; camera unpowered; try another USB port |
| `find_camera.py` finds nothing | camera still booting (wait 2 min); laptop not in the camera's subnet (Step 2); Windows Firewall blocking replies on a *Public* network (temporarily: Settings → Network → Ethernet → *Private*) |
| `401 Unauthorized` | wrong user/password in `.env` |
| `404` / `Not Found` | RTSP path differs on this firmware – check the camera page *Network → Port/RTSP* or ONVIF Device Manager |
| No audio stream | audio not enabled for the main stream (Step 4) |
| Audio stream but silent | microphone input disabled/volume 0 in the camera's audio page |
