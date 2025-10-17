
#!/usr/bin/env python3
"""
Docker Handy Menu (dmenu.py)
---------------------------------
A simple numbered menu for common Docker tasks.

Features:
  1) List running containers
  2) List all containers
  3) Start a container (pick from stopped)
  4) Stop a container (pick from running)
  5) Restart a container (pick from running/all)
  6) Show recent logs (pick container; tail N lines)
  7) Exec into a container shell (/bin/bash or /bin/sh)
  8) Show images
  9) Remove a container (pick from stopped)
 10) Prune dangling data (system prune -f)
 11) Show ports (from docker ps)
 12) Live stats (docker stats)
 13) Inspect a container (json)
 14) Networks (list & inspect one)
 15) Volumes (list & inspect one)
 16) Compose up/down (if docker-compose.* or compose.yaml in cwd)
 17) Rebuild (compose) & restart
 18) Rebuild (compose) with --no-cache
  q) Quit

Usage:
  python3 docker_menu.py

Notes:
  - Requires Docker CLI installed and running.
  - On macOS with zsh/bash, run directly or chmod +x docker_menu.py.
"""

import os
import shutil
import subprocess
import sys
from typing import List, Tuple

DOCKER = shutil.which("docker")

def check_docker():
    if not DOCKER:
        print("ERROR: Docker CLI not found on PATH. Install Docker Desktop or Docker Engine.")
        sys.exit(1)
    try:
        subprocess.run([DOCKER, "version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception as e:
        print("ERROR: Unable to talk to Docker. Is Docker Desktop running?\n", e)
        sys.exit(1)

def run(cmd: List[str], passthrough: bool = False) -> Tuple[int, str]:
    try:
        if passthrough:
            return subprocess.call(cmd), ""
        else:
            out = subprocess.run(cmd, capture_output=True, text=True, check=False)
            return out.returncode, out.stdout if out.stdout else out.stderr
    except KeyboardInterrupt:
        return 130, ""
    except Exception as e:
        return 1, f"ERROR running {' '.join(cmd)}\n{e}"

def pause():
    try:
        input("\nPress Enter to continue...")
    except EOFError:
        pass

def parse_ps(all_: bool = False) -> List[Tuple[str, str, str]]:
    fmt = "{{.ID}}\t{{.Names}}\t{{.Status}}"
    args = ["ps", "-a" if all_ else "", "--format", fmt]
    args = [a for a in args if a]
    code, out = run([DOCKER] + args)
    if code != 0:
        print(out)
        return []
    rows = []
    for line in (out or "").strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], parts[1], parts[2]))
    return rows

def choose(items: List[Tuple[str, str, str]], title: str) -> Tuple[str, str]:
    if not items:
        print("Nothing to choose from.")
        return "", ""
    print(f"\n{title}")
    print("-" * 60)
    for i, (cid, name, status) in enumerate(items, 1):
        print(f"{i:>2}) {name:<30} {cid}  [{status}]")
    while True:
        sel = input("Enter number (or q): ").strip().lower()
        if sel in ("q", "quit", "exit"):
            return "", ""
        if sel.isdigit():
            idx = int(sel)
            if 1 <= idx <= len(items):
                cid, name, _ = items[idx - 1]
                return cid, name
        print("Invalid selection.")

def containers_running():
    return [row for row in parse_ps(all_=False)]

def containers_all():
    return [row for row in parse_ps(all_=True)]

def containers_stopped():
    return [row for row in parse_ps(all_=True) if not row[2].lower().startswith("up ")]

def list_running():
    print("\nRunning containers:")
    code, out = run([DOCKER, "ps"])
    print(out)
    pause()

def list_all():
    print("\nAll containers:")
    code, out = run([DOCKER, "ps", "-a"])
    print(out)
    pause()

def start_container():
    items = containers_stopped()
    cid, name = choose(items, "Select a container to START")
    if not cid:
        return
    code, out = run([DOCKER, "start", cid])
    print(out or f"Started {name} ({cid})")
    pause()

def stop_container():
    items = containers_running()
    cid, name = choose(items, "Select a container to STOP")
    if not cid:
        return
    code, out = run([DOCKER, "stop", cid])
    print(out or f"Stopped {name} ({cid})")
    pause()

def restart_container():
    items = containers_all()
    cid, name = choose(items, "Select a container to RESTART")
    if not cid:
        return
    code, out = run([DOCKER, "restart", cid])
    print(out or f"Restarted {name} ({cid})")
    pause()

def show_logs():
    items = containers_all()
    cid, name = choose(items, "Select a container to view LOGS")
    if not cid:
        return
    try:
        n = input("Tail how many lines? (default 200): ").strip()
        n = str(int(n)) if n else "200"
    except ValueError:
        n = "200"
    run([DOCKER, "logs", "--tail", n, cid], passthrough=True)
    pause()

def exec_shell():
    items = containers_running()
    cid, name = choose(items, "Select a container to EXEC into")
    if not cid:
        return
    shell = "/bin/bash"
    print("Attempting /bin/bash (fallback to /bin/sh if missing).")
    code, _ = run([DOCKER, "exec", "-it", cid, shell], passthrough=True)
    if code != 0:
        run([DOCKER, "exec", "-it", cid, "/bin/sh"], passthrough=True)
    pause()

def show_images():
    code, out = run([DOCKER, "images"])
    print(out)
    pause()

def remove_container():
    items = containers_stopped()
    cid, name = choose(items, "Select a STOPPED container to REMOVE")
    if not cid:
        return
    confirm = input(f"Type 'delete {name}' to confirm: ").strip()
    if confirm != f"delete {name}":
        print("Cancelled.")
        pause()
        return
    code, out = run([DOCKER, "rm", cid])
    print(out or f"Removed {name} ({cid})")
    pause()

def prune():
    print("This will remove unused data (dangling images, stopped containers, networks, build cache).")
    sure = input("Type 'prune' to continue: ").strip().lower()
    if sure != "prune":
        print("Cancelled.")
        pause()
        return
    run([DOCKER, "system", "prune", "-f"], passthrough=True)
    pause()

def show_ports():
    fmt = "{{.Names}}\t{{.ID}}\t{{.Ports}}"
    code, out = run([DOCKER, "ps", "--format", fmt])
    if code != 0:
        print(out)
    else:
        print("\nName\tContainer ID\tPorts")
        print("-" * 60)
        print(out)
    pause()

def live_stats():
    print("Press Ctrl+C to exit live stats.")
    run([DOCKER, "stats"], passthrough=True)
    pause()

def inspect_container():
    items = containers_all()
    cid, name = choose(items, "Select a container to INSPECT (JSON)")
    if not cid:
        return
    run([DOCKER, "inspect", cid], passthrough=True)
    pause()

def networks_menu():
    code, out = run([DOCKER, "network", "ls"])
    print(out)
    nets = []
    for line in (out or "").strip().splitlines()[1:]:
        parts = line.split()
        if parts:
            nets.append(parts[-1])
    if not nets:
        pause()
        return
    choice = input("Inspect a network by name (or Enter to skip): ").strip()
    if choice and choice in nets:
        run([DOCKER, "network", "inspect", choice], passthrough=True)
    pause()

def volumes_menu():
    code, out = run([DOCKER, "volume", "ls"])
    print(out)
    vols = []
    for line in (out or "").strip().splitlines()[1:]:
        parts = line.split()
        if parts:
            vols.append(parts[-1])
    if not vols:
        pause()
        return
    choice = input("Inspect a volume by name (or Enter to skip): ").strip()
    if choice and choice in vols:
        run([DOCKER, "volume", "inspect", choice], passthrough=True)
    pause()

def find_compose_file():
    candidates = [
        "docker-compose.yml", "docker-compose.yaml",
        "compose.yml", "compose.yaml",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return ""

def compose_menu():
    compose_file = find_compose_file()
    if not compose_file:
        print("No compose file found in current directory.")
        pause()
        return
    print(f"Compose file: {compose_file}")
    print("1) docker compose up -d")
    print("2) docker compose down")
    print("3) docker compose ps")
    print("4) docker compose logs (tail 200)")
    print("q) Back")
    sel = input("Choose: ").strip().lower()
    if sel == "1":
        run([DOCKER, "compose", "-f", compose_file, "up", "-d"], passthrough=True)
    elif sel == "2":
        run([DOCKER, "compose", "-f", compose_file, "down"], passthrough=True)
    elif sel == "3":
        run([DOCKER, "compose", "-f", compose_file, "ps"], passthrough=True)
    elif sel == "4":
        run([DOCKER, "compose", "-f", compose_file, "logs", "--tail", "200"], passthrough=True)
    pause()

def compose_rebuild(no_cache: bool = False):
    compose_file = find_compose_file()
    if not compose_file:
        print("No compose file found in current directory.")
        pause()
        return
    print(f"Compose file: {compose_file}")
    if no_cache:
        print("Running: docker compose build --no-cache")
        run([DOCKER, "compose", "-f", compose_file, "build", "--no-cache"], passthrough=True)
    print("Running: docker compose up -d --build --force-recreate")
    run([DOCKER, "compose", "-f", compose_file, "up", "-d", "--build", "--force-recreate"], passthrough=True)
    pause()

def menu():
    while True:
        os.system("clear" if os.name != "nt" else "cls")
        print("DOCKER HANDY MENU")
        print("=================")
        print(" 1) List running containers")
        print(" 2) List all containers")
        print(" 3) Start a container")
        print(" 4) Stop a container")
        print(" 5) Restart a container")
        print(" 6) Show recent logs")
        print(" 7) Exec into a container shell")
        print(" 8) Show images")
        print(" 9) Remove a stopped container")
        print("10) Prune dangling data")
        print("11) Show ports")
        print("12) Live stats")
        print("13) Inspect a container (JSON)")
        print("14) Networks (list & inspect)")
        print("15) Volumes (list & inspect)")
        print("16) Compose up/down (if compose file here)")
        print("17) Rebuild (compose) & restart")
        print("18) Rebuild (compose) with --no-cache")
        print(" q) Quit")
        choice = input("\nSelect: ").strip().lower()
        if choice == "1":
            list_running()
        elif choice == "2":
            list_all()
        elif choice == "3":
            start_container()
        elif choice == "4":
            stop_container()
        elif choice == "5":
            restart_container()
        elif choice == "6":
            show_logs()
        elif choice == "7":
            exec_shell()
        elif choice == "8":
            show_images()
        elif choice == "9":
            remove_container()
        elif choice == "10":
            prune()
        elif choice == "11":
            show_ports()
        elif choice == "12":
            live_stats()
        elif choice == "13":
            inspect_container()
        elif choice == "14":
            networks_menu()
        elif choice == "15":
            volumes_menu()
        elif choice == "16":
            compose_menu()
        elif choice == "17":
            compose_rebuild(no_cache=False)
        elif choice == "18":
            compose_rebuild(no_cache=True)
        elif choice in ("q", "quit", "exit"):
            print("Bye!")
            break
        else:
            print("Unknown option.")
            pause()

if __name__ == "__main__":
    check_docker()
    menu()
