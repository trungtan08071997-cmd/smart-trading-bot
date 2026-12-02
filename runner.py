"""
discord_fix.py — Bản sửa của hàm discord() cho bot TAB 7.

LỖI GỐC: urllib mặc định gửi User-Agent "Python-urllib/3.12".
Discord nằm sau Cloudflare và chặn UA này bằng rule 1010 -> HTTP 403
(không phải webhook chết, không phải sai token).

PowerShell / Invoke-RestMethod gửi UA "Mozilla/5.0 ... PowerShell/7.x"
nên Cloudflare cho qua -> vì vậy test bằng PowerShell vẫn nhận tin.

Cách dùng:
    từ file chính:  from discord_fix import discord      (hoặc copy hàm vào)
    tự test:        python discord_fix.py --selftest
    gửi thật:       $env:DISCORD_WEBHOOK="https://discord.com/api/webhooks/..."; python discord_fix.py --ping
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

# Console Windows mặc định cp1252/cp437 -> print() chữ Việt hoặc emoji sẽ ném
# UnicodeEncodeError (nhất là khi chạy Task Scheduler / redirect log ra file).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# UA "lịch sự" mà Discord/Cloudflare chấp nhận. Đây là mấu chốt của bản vá.
WEBHOOK_UA = "DiscordBot (https://local.tab7, 1.0)"
FALLBACK_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
TIMEOUT = 15


def webhook_url() -> str | None:
    """Đọc env, cắt khoảng trắng / dấu nháy / newline do .env hoặc PowerShell để lại."""
    url = (os.environ.get("DISCORD_WEBHOOK") or "").strip().strip('"').strip("'").strip()
    # chấp nhận cả /api/webhooks/ và /api/v10/webhooks/, discord.com và discordapp.com
    if not url.startswith("https://") or "/webhooks/" not in url:
        return None
    # discordapp.com 301 -> discord.com; urllib sẽ đổi POST thành GET và tin KHÔNG được gửi.
    return url.replace("discordapp.com", "discord.com")


def _post(url: str, payload: dict, ua: str) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": ua,          # <-- DÒNG DUY NHẤT ĐÃ THIẾU TRONG CODE CŨ
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.status, r.read().decode("utf-8", "replace")


def _retry_after(err_body: str) -> float:
    try:
        return float(json.loads(err_body).get("retry_after", 2))
    except Exception:
        return 2.0


def discord(text: str, max_len: int = 1900, wait: bool = False) -> bool:
    """Gửi text (tự chia nhỏ). Trả về True nếu mọi chunk gửi được."""
    url = webhook_url()
    if not url:
        print("⚠️ DISCORD_WEBHOOK chưa set / sai định dạng — bỏ qua gửi Discord")
        return False
    if wait:  # ?wait=true -> Discord trả JSON thay vì 204, tiện xác nhận đã gửi
        url += ("&" if "?" in url else "?") + "wait=true"

    all_ok = True
    for i, chunk in enumerate([text[j:j + max_len] for j in range(0, len(text), max_len)], 1):
        sent = False
        for attempt in range(4):
            ua = WEBHOOK_UA if attempt == 0 else FALLBACK_UA  # 403 lần 1 -> thử UA khác
            try:
                status, _ = _post(url, {"content": chunk}, ua)
                if status in (200, 204):
                    print(f"✅ Đã gửi Discord (chunk {i}, HTTP {status})")
                    sent = True
                    break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")
                print(f"❌ Discord HTTP {e.code} (chunk {i}): {body[:300]}")
                if e.code == 429:
                    time.sleep(_retry_after(body))
                    continue
                if e.code >= 500:                      # lỗi tạm thời của Discord
                    time.sleep(2 ** attempt)
                    continue
                all_ok = False
                break      # 401/403/404 = sai token / webhook chết / bị chặn -> đừng retry
            except Exception as e:                     # timeout, DNS, mạng...
                print(f"⚠️ Discord lỗi mạng: {e}")
                time.sleep(1 + attempt)
        if not sent:
            all_ok = False
    return all_ok


def _selftest() -> None:
    fake = "https://discord.com/api/webhooks/000000000000000000/not-a-real-token"
    print("== Chứng minh lỗi 403 đến từ User-Agent ==")
    for label, ua in (("Python-urllib (code cũ)", None), ("DiscordBot UA (bản vá)", WEBHOOK_UA)):
        req = urllib.request.Request(
            fake,
            data=json.dumps({"content": "probe"}).encode(),
            headers={"Content-Type": "application/json", **({"User-Agent": ua} if ua else {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                print(f"{label:26} -> {r.status}")
        except urllib.error.HTTPError as e:
            print(f"{label:26} -> {e.code}  {e.read().decode('utf-8', 'replace')[:120]}")
        except Exception as e:
            print(f"{label:26} -> ERR {e}")
    print("\n403 + 'error code: 1010' = Cloudflare chặn UA, KHÔNG phải webhook của bạn hỏng.")
    print("404 'Unknown Webhook' = đã tới được Discord (token giả nên 404 là đúng).")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    elif "--ping" in sys.argv:
        print("kết quả:", discord("🔧 ping từ discord_fix.py"))
    else:
        print(__doc__)
