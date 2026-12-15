# DENIS

**Domestic Event Notification and Identification System**

DENIS is a low-cost embedded system that recognizes household sounds and
alerts a deaf person. A microphone node next to each sound source runs a small
sound event detection (SED) model on an ESP32-S3 and publishes the events over
MQTT.

Target sounds: doorbell, door knock, whistling kettle and phone ringing, plus
an "other" rejection class. A television that is always on is treated as a hard
negative.

## Proof of concept

For the PoC, DENIS stands for **Device for Embedded Noise-event Inference and
Signaling**: one node that detects the target sounds in a real home with the TV
on and signals them over the network. The wristband receiver is out of scope
for the PoC.

| Stage | Deliverable | Done when |
| --- | --- | --- |
| 1. Network | Teacher fine-tuned on our classes + int8 student within the memory/compute budget, running on the PC | Recall ≥ 90% per class; ≤ ~1 false alarm/day on continuous home audio with TV; int8 drop ≤ 2 pp |
| 2. Sensor | ESP32-S3 + INMP441 recording 16 kHz mono; log-mel computed on the device | No clipping; on-device log-mel matches Python; tens of hours recorded at home |
| 3. Hardware + signaling | Continuous on-device inference + MQTT event publishing | ≤ 200 ms per window (1 s, 0.5 s hop); device metrics match PC (±2 pp); event on PC in < 1 s |

## Pipeline

```
NODE (ESP32-S3)
INMP441 ─I²S 16 kHz─▶ log-mel 64 ─▶ int8 student ─▶ per-class probability every window (1 s, hop 0.5 s)
   ─▶ post-processing: smoothing · per-class threshold · hysteresis · gap tolerance · cooldown
   ─▶ MQTT casa/<node>/evento ─▶ PoC: display on the PC

PC (training)
public audio + home recordings ─▶ fPaSST teacher (PretrainedSED) fine-tuned on our classes
   ─▶ soft labels saved to disk (offline distillation) ─▶ student training (DCASE 2024 baseline as starting point)
   ─▶ int8 ─▶ .espdl / TFLite Micro
```

## Event contract

MQTT topic `casa/<node>/evento`:

```json
{"no": "cozinha-01", "evento": "chaleira", "estado": "inicio",
 "confianca": 0.93, "ts": "2026-12-02T10:15:03-03:00",
 "duracao_s": 0.0, "modelo": "aluno-v0.3"}
```

- `estado`: `inicio` → `continua` (periodic) → `fim`.
- `casa/<node>/status`: `online` / `offline` (retained, with Last Will).

## Repository layout

```
ml/         Stage 1 — teacher fine-tuning, distillation, student training, int8 export (PyTorch Lightning)
firmware/   Stages 2–3 — ESP-IDF: I²S capture, log-mel, inference, post-processing, MQTT
host/       PoC display: Mosquitto + Python subscriber
docs/       Design notes and decisions
```

## Status

Stage 0: setting up training infrastructure.

## License

Copyright (c) 2026 Ryan Gomes Torres Barbalho Costa. All rights reserved.
This repository is visible for reference only. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
