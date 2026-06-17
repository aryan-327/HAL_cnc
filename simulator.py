"""
CNC Milling Machine Digital Twin - Simulator
============================================
Generates realistic sensor data every second simulating gradual tool wear.
Publishes data to shared JSON file and listens for MQTT emergency stop.
"""

import json
import time
import math
import random
import signal
import sys
import os
import threading
from datetime import datetime
from pathlib import Path

# ── MQTT (optional – gracefully degrades if broker unavailable) ──────────────
try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

# ── Constants ────────────────────────────────────────────────────────────────
DATA_FILE        = Path(__file__).parent / "cnc_data.json"
HISTORY_FILE     = Path(__file__).parent / "cnc_history.json"
MQTT_BROKER      = os.environ.get("MQTT_BROKER", "broker.hivemq.com")
MQTT_PORT        = int(os.environ.get("MQTT_PORT", 1883))
MQTT_TOPIC_DATA  = "cnc/telemetry"
MQTT_TOPIC_CTRL  = "cnc/control"
MAX_HISTORY      = 500          # rolling window kept in history file
WEAR_RATE        = 0.0015       # % wear added per second  (100% ≈ 11 min)
FAILURE_TEMP     = 100.0        # °C – model failure threshold

# ── Global state ─────────────────────────────────────────────────────────────
_stop_event = threading.Event()
_tool_wear   = 0.0              # 0.0 – 1.0


# ── Signal / MQTT handlers ────────────────────────────────────────────────────
def _handle_sigterm(*_):
    print("[SIM] SIGTERM received – stopping gracefully.")
    _stop_event.set()


def _on_mqtt_message(client, userdata, msg):
    payload = msg.payload.decode().strip().upper()
    if payload == "STOP":
        print("[SIM] MQTT STOP command received – emergency halt!")
        _stop_event.set()


# ── Physics / noise helpers ───────────────────────────────────────────────────
def _gaussian(mean: float, std: float) -> float:
    return random.gauss(mean, std)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _compute_sensor_values(wear: float, t: float) -> dict:
    """
    Simulate physically-motivated sensor readings.

    - RPM drops slightly as tool wears (increased cutting resistance)
    - Temperature rises non-linearly with wear
    - Vibration increases quadratically with wear (chatter onset)
    - All readings include realistic Gaussian noise + a slow sinusoidal drift
    """
    # Slow sinusoidal drift (mimics thermal cycling of machine body)
    drift = math.sin(t / 60.0) * 0.5

    # ── Spindle RPM ──────────────────────────────────────────────────────────
    base_rpm   = 3000.0 * (1.0 - 0.12 * wear)          # max 12 % drop
    spindle_rpm = _gaussian(base_rpm + drift * 20, 15)
    spindle_rpm = _clamp(spindle_rpm, 1800, 3200)

    # ── Tool Temperature ─────────────────────────────────────────────────────
    base_temp   = 35.0 + 65.0 * (wear ** 0.8)           # non-linear ramp
    tool_temp   = _gaussian(base_temp + drift * 1.5, 0.8)
    tool_temp   = _clamp(tool_temp, 32.0, 105.0)

    # ── Vibration (mm/s²) ────────────────────────────────────────────────────
    base_vib    = 0.5 + 6.5 * (wear ** 1.6)             # quadratic onset
    vibration   = _gaussian(base_vib + drift * 0.1, 0.15)
    vibration   = _clamp(vibration, 0.2, 8.0)

    # ── Derived: Health Score (0 – 100) ──────────────────────────────────────
    # Weighted combination of normalised indicators (lower is worse)
    rpm_health  = (spindle_rpm - 1800) / (3200 - 1800)
    temp_health = 1.0 - (tool_temp - 32) / (FAILURE_TEMP - 32)
    vib_health  = 1.0 - (vibration - 0.2) / (8.0 - 0.2)
    health      = _clamp(
        (0.3 * rpm_health + 0.4 * temp_health + 0.3 * vib_health) * 100,
        0, 100
    )

    # ── OEE (Overall Equipment Effectiveness) ────────────────────────────────
    # Simplified: availability × performance × quality (all drop with wear)
    availability = 1.0 - 0.15 * wear
    performance  = spindle_rpm / 3000.0
    quality      = _clamp(1.0 - 1.5 * wear, 0.5, 1.0)
    oee          = availability * performance * quality * 100

    # ── Tool Wear % ──────────────────────────────────────────────────────────
    wear_pct = wear * 100.0

    # ── Failure Probability ──────────────────────────────────────────────────
    failure_prob = _clamp((tool_temp - 35) / (FAILURE_TEMP - 35), 0, 1) * 100

    return {
        "spindle_rpm"    : round(spindle_rpm, 1),
        "tool_temperature": round(tool_temp,   2),
        "vibration"      : round(vibration,    3),
        "health_score"   : round(health,       1),
        "oee"            : round(oee,           1),
        "tool_wear_pct"  : round(wear_pct,      1),
        "failure_prob"   : round(failure_prob,  1),
        "timestamp"      : datetime.utcnow().isoformat(),
        "wear_raw"       : round(wear, 4),
    }


# ── History management ────────────────────────────────────────────────────────
def _load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return []


def _save_history(history: list):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history[-MAX_HISTORY:], f)


# ── Main simulation loop ──────────────────────────────────────────────────────
def run():
    global _tool_wear

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT,  _handle_sigterm)

    # ── MQTT setup ────────────────────────────────────────────────────────────
    mqtt_client = None
    if MQTT_AVAILABLE:
        try:
            mqtt_client = mqtt.Client(client_id="cnc-simulator")
            mqtt_client.on_message = _on_mqtt_message
            mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=10)
            mqtt_client.subscribe(MQTT_TOPIC_CTRL)
            mqtt_client.loop_start()
            print(f"[SIM] MQTT connected → {MQTT_BROKER}:{MQTT_PORT}")
        except Exception as e:
            print(f"[SIM] MQTT unavailable ({e}) – continuing without broker.")
            mqtt_client = None

    history = _load_history()
    t_start = time.time()

    print("[SIM] CNC simulator started. Press Ctrl+C to stop.")

    while not _stop_event.is_set():
        t_now   = time.time()
        elapsed = t_now - t_start

        # Advance tool wear
        _tool_wear = _clamp(_tool_wear + WEAR_RATE, 0.0, 1.0)

        # Generate sensor snapshot
        data = _compute_sensor_values(_tool_wear, elapsed)
        data["elapsed_seconds"] = round(elapsed, 1)

        # Persist latest snapshot
        with open(DATA_FILE, "w") as f:
            json.dump(data, f)

        # Append to rolling history
        history.append(data)
        if len(history) % 10 == 0:          # flush every 10 seconds
            _save_history(history)

        # Publish via MQTT if connected
        if mqtt_client:
            try:
                mqtt_client.publish(MQTT_TOPIC_DATA, json.dumps(data))
            except Exception:
                pass

        # Status printout every 10 s
        if int(elapsed) % 10 == 0 and elapsed > 0:
            print(
                f"[SIM] t={elapsed:.0f}s | "
                f"RPM={data['spindle_rpm']} | "
                f"Temp={data['tool_temperature']}°C | "
                f"Vib={data['vibration']} | "
                f"Wear={data['tool_wear_pct']:.1f}% | "
                f"Health={data['health_score']}"
            )

        time.sleep(1.0)

    # ── Shutdown ──────────────────────────────────────────────────────────────
    _save_history(history)
    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

    # Write a sentinel so the UI can show "STOPPED"
    if DATA_FILE.exists():
        with open(DATA_FILE) as f:
            last = json.load(f)
        last["simulator_stopped"] = True
        with open(DATA_FILE, "w") as f:
            json.dump(last, f)

    print("[SIM] Simulator stopped. Goodbye.")
    sys.exit(0)


if __name__ == "__main__":
    run()
