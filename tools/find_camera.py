"""Find the IP camera on the cable (no internet or router needed). Read-only: sends discovery packets only.

    python tools/find_camera.py

1. Lists the laptop's network adapters and their IPv4 addresses.
2. ONVIF WS-Discovery: asks every ONVIF camera on every local network to announce itself (works even when the
   camera's IP is in a different subnet than the laptop).
3. Pings the usual CP PLUS / Dahua factory address 192.168.1.108 and prints the ARP table (devices recently seen).
"""
import re
import socket
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))

import psutil  # noqa: E402

PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
 <e:Header><w:MessageID>uuid:{id}</w:MessageID><w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
 <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>
 <e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>"""


def adapters():
    stats = psutil.net_if_stats()
    out = []
    for name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family == socket.AF_INET and not a.address.startswith("127."):
                out.append((name, a.address, a.netmask, stats.get(name).isup if name in stats else None))
    return out


def ws_discovery(local_ips, timeout=3.0):
    found = {}
    for ip in local_ips:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
            s.bind((ip, 0))
            s.settimeout(timeout)
            s.sendto(PROBE.format(id=uuid.uuid4()).encode(), ("239.255.255.250", 3702))
            while True:
                data, addr = s.recvfrom(65535)
                xaddrs = re.findall(r"<[^>]*XAddrs>([^<]+)</", data.decode(errors="ignore"))
                found[addr[0]] = (ip, xaddrs[0].split() if xaddrs else [])
        except socket.timeout:
            pass
        except OSError as e:
            print(f"  (could not probe from {ip}: {e})")
        finally:
            s.close()
    return found


def main():
    print("1) Network adapters with an IPv4 address:")
    ads = adapters()
    for name, ip, mask, up in ads:
        print(f"   {name:30s} {ip:15s} mask {mask:15s} {'up' if up else 'down'}")
    if not any(not n.lower().startswith(("wi-fi", "wlan", "bluetooth")) for n, *_ in ads):
        print("   ! No wired adapter with an IP yet - is the USB-to-Ethernet adapter plugged in and the camera powered?")

    print("\n2) ONVIF discovery (3 s per adapter)...")
    found = ws_discovery([ip for _, ip, _, _ in ads])
    if found:
        for cam_ip, (via, xaddrs) in found.items():
            print(f"   CAMERA FOUND at {cam_ip} (via laptop address {via})  ONVIF: {' '.join(xaddrs)}")
    else:
        print("   no ONVIF reply (normal if the laptop's wired adapter has no IP in the camera's subnet yet)")

    print("\n3) Ping 192.168.1.108 (common factory address):")
    r = subprocess.run(["ping", "-n", "2", "-w", "800", "192.168.1.108"], capture_output=True, text=True)
    print("   reachable" if "TTL=" in r.stdout else "   no reply")
    print("\n4) ARP table entries (devices the laptop has talked to recently):")
    arp = subprocess.run(["arp", "-a"], capture_output=True, text=True).stdout
    for line in arp.splitlines():
        if re.search(r"\d+\.\d+\.\d+\.\d+\s+[0-9a-f-]{17}\s+dynamic", line, re.I):
            print("  ", line.strip())


if __name__ == "__main__":
    main()
