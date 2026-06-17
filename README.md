# ⚙️ CNC Milling Machine Digital Twin

A production-ready industrial Digital Twin dashboard built with Python, Streamlit, and Plotly.

---

## 📁 Project Structure

```
cnc_digital_twin/
├── simulator.py       # Physics-based CNC sensor simulator (background process)
├── app.py             # Streamlit dashboard (main UI)
├── mqtt_client.py     # MQTT publish utility (emergency stop)
├── requirements.txt   # Python dependencies
├── cnc_data.json      # Latest sensor snapshot (auto-created)
└── cnc_history.json   # Rolling 500-point history (auto-created)
```

---

## 🚀 Quick Start

### 1. Create a virtual environment (recommended)

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the simulator (Terminal 1)

```bash
python simulator.py
```

You should see output like:
```
[SIM] CNC simulator started. Press Ctrl+C to stop.
[SIM] t=10s | RPM=2998.3 | Temp=36.8°C | Vib=0.512 | Wear=1.5% | Health=97.2
```

### 4. Launch the dashboard (Terminal 2)

```bash
streamlit run app.py
```

The dashboard will open at **http://localhost:8501**

---

## 🖥️ Dashboard Features

| Feature | Description |
|---|---|
| KPI Cards | Live RPM, Temperature, Vibration, Health Score |
| Gauges | OEE %, Tool Wear %, Health Score, Anomaly Detection |
| Trend Charts | Smooth Plotly charts for all 3 sensors with warning/critical lines |
| AI Prediction | Linear Regression → "Remaining Minutes Before Failure" |
| Anomaly Detection | Isolation Forest on [vibration + temperature + RPM] |
| Maintenance Panel | Auto-generated prioritised recommendations |
| Emergency Stop | Red button → MQTT `cnc/control` → STOP payload |
| PDF Report | Full diagnostic report via ReportLab |
| Sensor Log | Expandable last-30-readings table |

---

## 🌡️ Simulator Behaviour

| Parameter | Healthy | Warning | Critical |
|---|---|---|---|
| Spindle RPM | ~3000 | ~2400 | ~2000 |
| Temperature | ~35°C | ~65°C | >80°C |
| Vibration | ~0.5 mm/s² | ~2.5 mm/s² | >5.0 mm/s² |
| Health Score | 70–100 | 40–70 | 0–40 |

- Tool wear increases by ~0.15% per second
- Full wear-to-failure cycle ≈ **11 minutes** from start
- All sensors include Gaussian noise + sinusoidal thermal drift

---

## 🔌 MQTT Configuration (optional)

By default the project uses the free public broker `broker.hivemq.com:1883`.

Override with environment variables:

```bash
export MQTT_BROKER=your-broker-host
export MQTT_PORT=1883
python simulator.py
```

The Emergency Stop button publishes:
- **Topic:** `cnc/control`
- **Payload:** `STOP`

The simulator subscribes to this topic and terminates immediately on receipt.

> **MQTT optional:** If `paho-mqtt` cannot reach the broker, the app gracefully
> falls back to a file-based stop sentinel (`simulator_stopped: true` in `cnc_data.json`).

---

## ❓ Why Not Google Colab?

| Requirement | Colab Problem |
|---|---|
| Streamlit server | Requires `localtunnel`/`ngrok` hacks; sessions expire |
| MQTT broker | No persistent broker; external broker needed |
| Background subprocess | `simulator.py` fragile in Colab notebooks |
| PDF download | Awkward `files.download()` workaround |
| 24/7 uptime | Impossible on free tier |

**Use this locally** with `python simulator.py` + `streamlit run app.py` for the full experience.

---

## 🛠️ Troubleshooting

**"No data" on dashboard**
→ Make sure `simulator.py` is running in a separate terminal.

**MQTT OFFLINE badge**
→ Harmless — emergency stop still works via file sentinel. Check your internet connection or set a local broker.

**PDF download button not visible**
→ Install `reportlab`: `pip install reportlab`

**Charts not updating**
→ The dashboard auto-refreshes every 1.2 seconds. If it freezes, refresh the browser tab.
