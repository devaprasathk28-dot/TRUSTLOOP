
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
MOSQUITTO = Path(r"C:\Program Files\Mosquitto\mosquitto.exe")
MOSQUITTO_CONF = Path(r"C:\Program Files\Mosquitto\mosquitto.conf")

USB_ID = r"USB\VID_10C4&PID_EA60"
POLL_SECONDS = 2
DISCONNECT_GRACE_SECONDS = 8

broker = None
gateway = None
gateway_pids = set()
stopping = False


def load_env():
    """Load TRUSTLOOP settings without printing secrets."""
    env_file = ROOT / ".env"
    if not env_file.is_file():
        raise FileNotFoundError(f"Missing configuration file: {env_file}")

    for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key.startswith("TRUSTLOOP_"):
            os.environ[key] = value

    if not os.environ.get("TRUSTLOOP_MQTT_PASSWORD"):
        raise RuntimeError("TRUSTLOOP_MQTT_PASSWORD is missing from .env")


def esp32_connected():
    """Detect the Silicon Labs USB-to-UART adapter."""
    command = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        (
            "Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue "
            "| Where-Object { $_.InstanceId -like "
            "'USB\\VID_10C4&PID_EA60*' } "
            "| Select-Object -First 1 -ExpandProperty InstanceId"
        ),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        return USB_ID.lower() in result.stdout.lower()
    except (subprocess.SubprocessError, OSError):
        return False


def mqtt_is_ready():
    host = os.environ.get("TRUSTLOOP_MQTT_HOST", "127.0.0.1")
    port = int(os.environ.get("TRUSTLOOP_MQTT_PORT", "1883"))
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def start_owned_broker_if_needed():
    """Start Mosquitto only if no broker is listening."""
    global broker

    if mqtt_is_ready():
        print("Using existing MQTT broker; controller will not stop it.")
        return True

    if not MOSQUITTO.is_file() or not MOSQUITTO_CONF.is_file():
        raise FileNotFoundError("Mosquitto executable or config is missing.")

    print("Starting controller-owned MQTT broker...")
    broker = subprocess.Popen(
        [str(MOSQUITTO), "-c", str(MOSQUITTO_CONF)],
        cwd=str(MOSQUITTO.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )

    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if broker.poll() is not None:
            print("ERROR: Mosquitto exited during startup.")
            broker = None
            return False
        if mqtt_is_ready():
            print("MQTT broker is ready.")
            return True
        time.sleep(0.5)

    print("ERROR: MQTT broker did not become ready.")
    stop_owned_broker()
    return False


def capture_gateway_tree():
    """Refresh the process IDs belonging to this gateway launch."""
    if gateway is None:
        return

    try:
        root_process = psutil.Process(gateway.pid)
        gateway_pids.add(root_process.pid)
        gateway_pids.update(
            child.pid for child in root_process.children(recursive=True)
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def start_gateway():
    global gateway, gateway_pids

    if not PYTHON.is_file():
        raise FileNotFoundError(f"Project Python not found: {PYTHON}")

    print("Starting TRUSTLOOP gateway...")
    gateway_pids = set()
    gateway = subprocess.Popen(
        [str(PYTHON), "-m", "app.gateway"],
        cwd=str(ROOT),
        env=os.environ.copy(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )

    time.sleep(2)
    capture_gateway_tree()

    if gateway.poll() is not None:
        print("ERROR: Gateway exited. Check logs/gateway.log.")
        stop_gateway()
        return False

    print("TRUSTLOOP gateway started.")
    return True


def stop_gateway():
    """Stop only the process tree captured from this controller's launch."""
    global gateway, gateway_pids

    capture_gateway_tree()

    processes = []
    for pid in list(gateway_pids):
        try:
            processes.append(psutil.Process(pid))
        except psutil.NoSuchProcess:
            pass

    # Stop descendants before the parent.
    processes.sort(
        key=lambda proc: len(proc.parents()),
        reverse=True,
    )

    for proc in processes:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(processes, timeout=5)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if alive:
        psutil.wait_procs(alive, timeout=3)

    gateway = None
    gateway_pids = set()
    print("Controller-managed gateway stopped.")


def stop_owned_broker():
    """Never stop a broker that existed before this controller."""
    global broker

    if broker is None:
        return

    if broker.poll() is None:
        print("Stopping controller-owned MQTT broker...")
        broker.terminate()
        try:
            broker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            broker.kill()
            broker.wait(timeout=3)

    broker = None


def stop_owned_services():
    stop_gateway()
    stop_owned_broker()


def handle_exit(signum=None, frame=None):
    global stopping
    stopping = True


def main():
    global stopping

    if os.name != "nt":
        raise RuntimeError("This controller is designed for Windows.")

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    load_env()
    print("TRUSTLOOP USB controller running.")
    print("Waiting for the ESP32 USB adapter...")

    active = False
    disconnected_since = None

    try:
        while not stopping:
            present = esp32_connected()

            if present:
                disconnected_since = None

                if not active:
                    print("ESP32 detected.")
                    if start_owned_broker_if_needed():
                        active = start_gateway()
                    if not active:
                        print("Startup failed; will retry while USB remains connected.")

                elif gateway is None or gateway.poll() is not None:
                    print("Gateway exited; restarting it.")
                    stop_gateway()
                    active = start_gateway()

            elif active:
                if disconnected_since is None:
                    disconnected_since = time.monotonic()
                    print("USB disconnected; waiting for reconnection.")

                elif time.monotonic() - disconnected_since >= DISCONNECT_GRACE_SECONDS:
                    stop_owned_services()
                    active = False
                    disconnected_since = None
                    print("Pipeline stopped. Waiting for ESP32.")

            time.sleep(POLL_SECONDS)

    finally:
        stop_owned_services()
        print("TRUSTLOOP USB controller stopped.")


if __name__ == "__main__":
    main()
