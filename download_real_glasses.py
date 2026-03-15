"""
Download large curated set of real glasses images from pngimg.com
License: CC BY-NC 4.0 (Attribution-NonCommercial)
Source: https://pngimg.com
"""
import os
import ssl
import re
import urllib.request
import time

OUTPUT_DIR = "data/realglass"
os.makedirs(OUTPUT_DIR, exist_ok=True)

try:
    import certifi
    ssl_context = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    ssl_context = ssl._create_unverified_context()

HEADERS = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}

def get_download_url(page_id):
    """Scrape the actual download URL from a pngimg.com image page."""
    url = f"https://pngimg.com/image/{page_id}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, context=ssl_context, timeout=15) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
    # Find the download link: /d/something_PNGxxx.png
    match = re.search(r'href="(/d/[^"]+\.png)"', html)
    if match:
        return "https://pngimg.com" + match.group(1)
    return None

def download_image(page_id, prefix, index, total):
    """Download image by scraping its page for the real URL."""
    filepath = os.path.join(OUTPUT_DIR, f"{prefix}_{page_id}.png")
    if os.path.exists(filepath) and os.path.getsize(filepath) > 100:
        return "skip", f"{prefix}_{page_id}.png (exists)"
    
    try:
        dl_url = get_download_url(page_id)
        if not dl_url:
            return "fail", f"{prefix}_{page_id}: no download URL found"
        
        req = urllib.request.Request(dl_url, headers=HEADERS)
        with urllib.request.urlopen(req, context=ssl_context, timeout=30) as resp:
            data = resp.read()
        if len(data) < 100:
            return "fail", f"{prefix}_{page_id}: empty response"
        with open(filepath, 'wb') as f:
            f.write(data)
        return "ok", f"{prefix}_{page_id}.png ({len(data)//1024} KB)"
    except Exception as e:
        return "fail", f"{prefix}_{page_id}: {e}"

# ============================================================
# GLASSES (reading/optical) - 48 images
# ============================================================
glasses_ids = [
    54345, 54319, 54314, 54330, 54308, 54305, 54304, 54311, 54313, 54310,
    54312, 54318, 54326, 54325, 54278, 54250, 54348, 54270, 54269, 54268,
    54266, 54265, 54247, 54246, 54243, 54356, 54354, 54352, 54351, 54342,
    54336, 54335, 54307, 54292, 54291, 54283, 54277, 54273, 54272, 54258,
    54256, 54255, 54254, 54253, 54252, 54251, 54249, 54260,
]

# ============================================================
# SUNGLASSES - 50 images
# ============================================================
sunglasses_ids = [
    54511, 54508, 54507, 54506, 54488, 54480, 54478, 54476,
    54452, 54450, 54445, 54431, 54426, 54421, 54418, 54416,
    54415, 54411, 54403, 54402, 54401, 54400, 54396, 54395,
    54393, 54392, 54381, 54380, 54378, 54377, 54372, 54370,
    54369, 54362, 54359, 54357, 54361, 54374, 54373, 54447,
    54491, 54490, 54457, 54454, 54453, 54423, 54494, 54500,
    54509, 54499,
]

# Remove old misnamed files from first attempt
for old in list(os.listdir(OUTPUT_DIR)):
    if old.startswith("real_"):
        os.remove(os.path.join(OUTPUT_DIR, old))
        print(f"  🗑️  Removed old file: {old}")

# Download glasses
print("=" * 60)
print(f"DOWNLOADING GLASSES ({len(glasses_ids)} images)")
print("=" * 60)
stats = {"ok": 0, "skip": 0, "fail": 0}
for i, gid in enumerate(glasses_ids):
    status, msg = download_image(gid, "glasses", i, len(glasses_ids))
    icon = {"ok": "✅", "skip": "⏭️ ", "fail": "❌"}[status]
    print(f"  {icon} [{i+1}/{len(glasses_ids)}] {msg}")
    stats[status] += 1
    if status == "ok":
        time.sleep(0.5)
print(f"\nGlasses: {stats['ok']} new, {stats['skip']} existing, {stats['fail']} failed")

# Download sunglasses
print("\n" + "=" * 60)
print(f"DOWNLOADING SUNGLASSES ({len(sunglasses_ids)} images)")
print("=" * 60)
s_stats = {"ok": 0, "skip": 0, "fail": 0}
for i, sid in enumerate(sunglasses_ids):
    status, msg = download_image(sid, "sunglasses", i, len(sunglasses_ids))
    icon = {"ok": "✅", "skip": "⏭️ ", "fail": "❌"}[status]
    print(f"  {icon} [{i+1}/{len(sunglasses_ids)}] {msg}")
    s_stats[status] += 1
    if status == "ok":
        time.sleep(0.5)
print(f"\nSunglasses: {s_stats['ok']} new, {s_stats['skip']} existing, {s_stats['fail']} failed")

# Final summary
total_ok = stats['ok'] + stats['skip'] + s_stats['ok'] + s_stats['skip']
total_fail = stats['fail'] + s_stats['fail']
print("\n" + "=" * 60)
print(f"TOTAL: {total_ok} images in {OUTPUT_DIR}/")
print(f"  Failed: {total_fail}")

# Verify
import glob
pngs = glob.glob(os.path.join(OUTPUT_DIR, "*.png"))
valid = [p for p in pngs if os.path.getsize(p) > 100]
print(f"  Valid PNG files on disk: {len(valid)}")
print("=" * 60)
