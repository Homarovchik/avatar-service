import os, time, pathlib, httpx, uuid

BASE = os.environ.get("API_BASE", "http://localhost:8000")
TOKEN = os.environ["API_TOKEN"]
PHOTO = pathlib.Path(os.environ.get("PHOTO", "data/test/portrait.jpg"))
PRESET = int(os.environ.get("PRESET_ID", "1"))
H = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/octet-stream"}
RUN_ID = uuid.uuid4().hex[:8]  # уникальный суффикс для каждого прогона

def run(client, tag):
    r = client.post(f"{BASE}/api/v1/jobs/raw",
                    params={"preset_id": PRESET, "external_ref": f"bench-{tag}-{RUN_ID}"},
                    content=PHOTO.read_bytes(), headers=H, timeout=60)
    r.raise_for_status()
    jid = r.json()["job_id"]
    while True:
        s = client.get(f"{BASE}/api/v1/jobs/{jid}",
                       headers={"Authorization": f"Bearer {TOKEN}"}, timeout=30).json()
        if s["status"] in ("done", "failed"):
            return jid, s
        time.sleep(2)

with httpx.Client() as c:
    print("прогрев..."); run(c, "warmup")
    ids = []
    for i in range(1, 6):
        jid, s = run(c, f"run{i}")
        ids.append(jid)
        print(i, jid, s["status"], s.get("similarity"))
    print("\nJOB_IDS:", ",".join(f"'{x}'" for x in ids))