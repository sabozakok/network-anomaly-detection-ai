# Network Anomaly Detection (Cyber + AI)

AI-powered network anomaly detection project designed for portfolio use in cybersecurity, SOC, NOC, and enterprise infrastructure roles.

## Features
- Synthetic network traffic generator
- Supervised anomaly detection model
- Flask API for real-time predictions
- Web dashboard for manual testing
- Docker support
- Saved model + metrics artifacts

## Project Structure
```text
network_anomaly_detection_ai/
├── data/
│   └── generate_network_data.py
├── models/
│   └── train_model.py
├── api/
│   ├── app.py
│   ├── requirements.txt
│   └── templates/
│       └── index.html
├── artifacts/
│   ├── network_anomaly_model.pkl
│   ├── model_columns.json
│   └── metrics.json
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Use Case
Detect suspicious network behavior such as:
- unusually high packet rates
- abnormal connection attempts
- off-hour traffic bursts
- suspicious port targeting
- anomalous bytes sent / received
- rare protocol / flag combinations

## Quick Start

### 1) Generate dataset
```bash
python data/generate_network_data.py
```

### 2) Train model
```bash
python models/train_model.py
```

### 3) Run API
```bash
cd api
pip install -r requirements.txt
python app.py
```

Open:
```text
http://127.0.0.1:5001
```

## API Example
POST `/predict`

```json
{
  "duration": 12.5,
  "src_bytes": 25000,
  "dst_bytes": 1800,
  "wrong_fragment": 0,
  "urgent": 0,
  "hot": 2,
  "num_failed_logins": 0,
  "logged_in": 1,
  "count": 40,
  "srv_count": 35,
  "serror_rate": 0.05,
  "srv_serror_rate": 0.07,
  "same_srv_rate": 0.82,
  "diff_srv_rate": 0.12,
  "dst_host_count": 130,
  "dst_host_srv_count": 95,
  "dst_host_same_srv_rate": 0.74,
  "dst_host_diff_srv_rate": 0.16,
  "protocol_type": "tcp",
  "service": "http",
  "flag": "SF"
}
```

## Target Roles
- Cybersecurity Engineer
- SOC Analyst
- Security Architect
- Network Security Specialist
- AI-Enabled Infrastructure Architect

## Notes
This project uses synthetic but realistic network behavior for portfolio demonstration.
