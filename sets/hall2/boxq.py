#!/usr/bin/env python3
"""Job queue and resource guard for a rented GPU box. Standard library only.

    python3 boxq.py jobs.tsv            (run it in the background from the first minute of a rental)

jobs.tsv, one job per line, tab separated, re-read every cycle so jobs can be appended while it runs:
    name <TAB> gpu <TAB> vram_gb <TAB> ram_gb <TAB> shell command
    gpu: "any" (the card with most free memory), a card index, or "none" (CPU-only job)

What it does every 5 seconds:
  * logs GPU memory/load per card, free RAM and load average to guard.log (one line; `tail -1 guard.log` is the status)
  * starts a waiting job only when its card has vram_gb + 1 GB free and the box has ram_gb + 4 GB of RAM available,
    counting memory promised to jobs started in the last 90 s that have not claimed it yet
  * RAM low (< 3 GB available): pauses the youngest job (SIGSTOP); resumes it (SIGCONT) when 8 GB is available again
  * RAM critical (< 1.5 GB) or a card out of memory with two or more jobs on it: stops the youngest job there and puts
    it back in the queue. Pausing cannot free memory, so this is the only safe move; jobs must be resumable.
  * a finished job leaves logs/<name>.ok and is never run again; a failed job is retried twice, then logs/<name>.fail
Only processes this script started are ever paused or stopped. Create a file named STOP beside it to end the loop.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "jobs.tsv"
LOGS = HERE / "logs"
LOGS.mkdir(exist_ok=True)
GUARD = HERE / "guard.log"
RAM_PAUSE, RAM_RESUME, RAM_KILL, GRACE = 3.0, 8.0, 1.5, 90


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [tuple(float(v) for v in line.split(",")) for line in out.strip().splitlines()]
    except Exception:
        return []


def ram_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return 0.0


def read_jobs():
    jobs = []
    if JOBS.exists():
        for line in JOBS.read_text().splitlines():
            p = line.split("\t", 4)
            if len(p) == 5 and not line.startswith("#"):
                jobs.append(dict(name=p[0], gpu=p[1], vram=float(p[2]), ram=float(p[3]), cmd=p[4]))
    return jobs


def log(msg):
    with open(GUARD, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


running, tries, paused = {}, {}, set()          # name -> dict(proc, gpu, vram, ram, t0)


def stop(name, why):
    r = running.pop(name)
    try:
        os.killpg(r["proc"].pid, signal.SIGCONT)
        os.killpg(r["proc"].pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    paused.discard(name)
    log(f"REQUEUE {name}: {why}")


while not (HERE / "STOP").exists():
    g, ram, now = gpus(), ram_available(), time.time()
    for name, r in list(running.items()):                               # finished jobs
        code = r["proc"].poll()
        if code is None:
            continue
        del running[name]
        paused.discard(name)
        if code == 0:
            (LOGS / f"{name}.ok").write_text(f"{now - r['t0']:.0f}s\n")
            log(f"DONE {name} in {now - r['t0']:.0f}s")
        else:
            tries[name] = tries.get(name, 0) + 1
            log(f"FAILED {name} exit {code} (try {tries[name]})")
            if tries[name] >= 3:
                (LOGS / f"{name}.fail").write_text(f"exit {code}\n")

    young = sorted(running, key=lambda n: -running[n]["t0"])            # youngest first
    if ram < RAM_KILL and young:
        stop(young[0], f"RAM {ram:.1f} GB available")
    elif ram < RAM_PAUSE:
        for n in young:
            if n not in paused:
                os.killpg(running[n]["proc"].pid, signal.SIGSTOP)
                paused.add(n)
                log(f"PAUSE {n}: RAM {ram:.1f} GB available")
                break
    elif ram > RAM_RESUME and paused:
        n = sorted(paused, key=lambda n: running[n]["t0"])[0]
        os.killpg(running[n]["proc"].pid, signal.SIGCONT)
        paused.discard(n)
        log(f"RESUME {n}: RAM {ram:.1f} GB available")
    for i, (used, total, _) in enumerate(g):                            # a card that is full with several jobs on it
        on = [n for n in young if running[n]["gpu"] == i]
        if total - used < 400 and len(on) >= 2:
            stop(on[0], f"GPU {i} has {total - used:.0f} MB free")

    promised_ram = sum(r["ram"] for r in running.values() if now - r["t0"] < GRACE)
    for j in read_jobs():                                               # admission
        n = j["name"]
        if n in running or (LOGS / f"{n}.ok").exists() or (LOGS / f"{n}.fail").exists() or paused:
            continue
        if ram - promised_ram < j["ram"] + 4:
            continue
        card = None
        if j["gpu"] != "none":
            free = {i: (t - u) / 1024 - sum(r["vram"] for r in running.values() if r["gpu"] == i and now - r["t0"] < GRACE)
                    for i, (u, t, _) in enumerate(g)}
            want = [int(j["gpu"])] if j["gpu"].isdigit() else sorted(free, key=lambda i: -free[i])
            card = next((i for i in want if i in free and free[i] >= j["vram"] + 1), None)
            if card is None:
                continue
        env = dict(os.environ)
        if card is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(card)
        proc = subprocess.Popen(j["cmd"], shell=True, env=env, start_new_session=True, cwd=str(HERE),
                                stdout=open(LOGS / f"{n}.log", "a"), stderr=subprocess.STDOUT)
        running[n] = dict(proc=proc, gpu=card, vram=j["vram"], ram=j["ram"], t0=now)
        promised_ram += j["ram"]
        log(f"START {n} on {'cpu' if card is None else 'gpu ' + str(card)}")

    waiting = [j["name"] for j in read_jobs() if j["name"] not in running and not (LOGS / f"{j['name']}.ok").exists() and not (LOGS / f"{j['name']}.fail").exists()]
    cards = " ".join(f"g{i}:{u / 1024:.0f}/{t / 1024:.0f}G,{int(p)}%" for i, (u, t, p) in enumerate(g))
    log(f"STATE {cards} ram_free:{ram:.0f}G load:{os.getloadavg()[0]:.0f} running:{','.join(running) or '-'} paused:{','.join(paused) or '-'} "
        f"waiting:{len(waiting)}{' IDLE' if not running and not waiting else ''}")
    time.sleep(5)
