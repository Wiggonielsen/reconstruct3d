#!/usr/bin/env python
"""Screenshot a URL with headless Chrome via CDP, after a real-time delay.
Usage: shot.py <url> <out.png> [wait_seconds]"""
import base64, json, subprocess, sys, time, urllib.request

import websocket

url, out = sys.argv[1], sys.argv[2]
wait = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
port = 9333
chrome = subprocess.Popen(
    ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
     "--headless=new", "--no-first-run", f"--remote-debugging-port={port}", "--remote-allow-origins=*",
     "--window-size=1280,800", "about:blank"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            targets = json.load(urllib.request.urlopen(
                f"http://127.0.0.1:{port}/json"))
            page = next(t for t in targets if t["type"] == "page")
            break
        except Exception:
            time.sleep(0.3)
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=60)
    mid = 0
    def send(method, **params):
        global mid
        mid += 1
        ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(ws.recv())
            if msg.get("id") == mid:
                return msg.get("result", {})
    send("Page.enable")
    send("Page.navigate", url=url)
    time.sleep(wait)
    shot = send("Page.captureScreenshot", format="png")
    with open(out, "wb") as f:
        f.write(base64.b64decode(shot["data"]))
    print(f"wrote {out}")
finally:
    chrome.terminate()
