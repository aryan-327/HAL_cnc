"""
CNC Digital Twin – MQTT Client Utility
=======================================
Thin wrapper around Paho MQTT for publishing control commands from the UI.
Provides a synchronous publish_stop() used by the Streamlit emergency stop button.
"""

import os
import json
import time
from datetime import datetime

MQTT_BROKER     = os.environ.get("MQTT_BROKER", "broker.hivemq.com")
MQTT_PORT       = int(os.environ.get("MQTT_PORT", 1883))
MQTT_TOPIC_CTRL = "cnc/control"
MQTT_TOPIC_DATA = "cnc/telemetry"


def _make_client(client_id: str = "cnc-ui"):
    """Return a connected Paho MQTT client, or None if Paho is unavailable."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        return None

    try:
        client = mqtt.Client(client_id=client_id)
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=5)
        return client
    except Exception as e:
        print(f"[MQTT] Could not connect to broker: {e}")
        return None


def publish_stop() -> bool:
    """
    Publish an emergency STOP command to cnc/control.
    Returns True on success, False if broker unreachable.
    """
    client = _make_client("cnc-ui-stop")
    if client is None:
        return False

    try:
        info = client.publish(MQTT_TOPIC_CTRL, "STOP", qos=1)
        info.wait_for_publish(timeout=3)
        client.disconnect()
        return True
    except Exception as e:
        print(f"[MQTT] publish_stop failed: {e}")
        return False


def publish_command(command: str, payload: dict | None = None) -> bool:
    """
    Generic command publisher.
    command: string command name (e.g. "PAUSE", "RESUME")
    payload: optional dict merged into the message
    """
    client = _make_client("cnc-ui-cmd")
    if client is None:
        return False

    message = {
        "command"  : command.upper(),
        "timestamp": datetime.utcnow().isoformat(),
        **(payload or {}),
    }

    try:
        info = client.publish(MQTT_TOPIC_CTRL, json.dumps(message), qos=1)
        info.wait_for_publish(timeout=3)
        client.disconnect()
        return True
    except Exception as e:
        print(f"[MQTT] publish_command failed: {e}")
        return False


def get_broker_status() -> dict:
    """Ping the broker and return connection metadata."""
    client = _make_client("cnc-ui-ping")
    if client is None:
        return {"connected": False, "broker": MQTT_BROKER, "reason": "paho-mqtt not installed"}

    try:
        client.disconnect()
        return {"connected": True, "broker": MQTT_BROKER, "port": MQTT_PORT}
    except Exception as e:
        return {"connected": False, "broker": MQTT_BROKER, "reason": str(e)}
