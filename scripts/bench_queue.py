import os, time, statistics, psycopg2

N = int(os.environ["N"])
conn = psycopg2.connect(host="localhost", port=5433,
                        user=os.environ["POSTGRES_USER"],
                        password=os.environ["POSTGRES_PASSWORD"],
                        dbname=os.environ["POSTGRES_DB"])
conn.autocommit = True
cur = conn.cursor()

cur.execute("DELETE FROM jobs WHERE external_ref='bench'")
cur.execute("""
    INSERT INTO jobs (id, status, preset_id, external_ref, input_path, attempts, created_at)
    SELECT gen_random_uuid(), 'queued', 1, 'bench', '/data/inputs/bench.png', 0,
           now() - (i || ' seconds')::interval
    FROM generate_series(1, %s) AS i
""", (N,))
cur.execute("ANALYZE jobs")

Q = "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED"

cur.execute(Q)                                   # прогрев
times = []
for _ in range(5):
    t0 = time.perf_counter()
    cur.execute(Q)
    times.append((time.perf_counter() - t0) * 1000)

cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + Q)
plan = "\n".join(r[0] for r in cur.fetchall())
exec_ms = float(plan.split("Execution Time:")[1].split("ms")[0].strip())
print(f"N={N} client_median={statistics.median(times):.2f} ms " 
      f"server_exec={exec_ms:.3f} ms runs={[round(t,2) for t in times]}")
print(plan)
cur.execute("DELETE FROM jobs WHERE external_ref='bench'")