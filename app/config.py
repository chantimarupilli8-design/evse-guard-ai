"""Configuration, report constants, team metadata, and reference simulated metrics."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "evse_guard.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SYNTHETIC_CSV = DATA_DIR / "evse_synthetic_5000.csv"
SAMPLE_CSV = DATA_DIR / "sample_upload.csv"
MODEL_PATH = ARTIFACTS_DIR / "transformer_evse.pt"
SCALER_PATH = ARTIFACTS_DIR / "scaler.json"
EVAL_PATH = ARTIFACTS_DIR / "evaluation.json"

# Exact feature columns matching Report Table 5.2.2
FEATURE_COLUMNS = [
    "flow_duration",
    "protocol_code",
    "source_port",
    "dest_port",
    "packet_count",
    "byte_count",
    "avg_packet_size",
    "failed_auth_count",
    "data_change_flag",
]

FEATURE_DISPLAY_NAMES = {
    "flow_duration": "Flow Duration",
    "protocol_code": "Protocol Code",
    "source_port": "Source Port",
    "dest_port": "Destination Port",
    "packet_count": "Packet Count",
    "byte_count": "Byte Count",
    "avg_packet_size": "Avg Packet Size",
    "failed_auth_count": "Failed Auth Count",
    "data_change_flag": "Data Change Flag",
}

FEATURE_SHORT_NAMES = [
    "Duration",
    "Protocol",
    "SrcPort",
    "DstPort",
    "Packets",
    "Bytes",
    "AvgPkt",
    "FailAuth",
    "ChgFlag",
]

# Accept common CSV header aliases so flexible student CSVs work seamlessly
COLUMN_ALIASES = {
    "flowduration": "flow_duration",
    "flow_duration": "flow_duration",
    "duration": "flow_duration",
    "protocolcode": "protocol_code",
    "protocol_code": "protocol_code",
    "protocol": "protocol_code",
    "sourceport": "source_port",
    "source_port": "source_port",
    "srcport": "source_port",
    "src_port": "source_port",
    "destport": "dest_port",
    "dest_port": "dest_port",
    "destinationport": "dest_port",
    "destination_port": "dest_port",
    "dstport": "dest_port",
    "dst_port": "dest_port",
    "packetcount": "packet_count",
    "packet_count": "packet_count",
    "packets": "packet_count",
    "bytecount": "byte_count",
    "byte_count": "byte_count",
    "bytes": "byte_count",
    "avgpacketsize": "avg_packet_size",
    "avg_packet_size": "avg_packet_size",
    "averagepacketsize": "avg_packet_size",
    "average_packet_size": "avg_packet_size",
    "avgpktsize": "avg_packet_size",
    "failedauthcount": "failed_auth_count",
    "failed_auth_count": "failed_auth_count",
    "failedauthenticationcount": "failed_auth_count",
    "failed_authentication_count": "failed_authentication_count",
    "failedlogins": "failed_auth_count",
    "failed_logins": "failed_auth_count",
    "datachangeflag": "data_change_flag",
    "data_change_flag": "data_change_flag",
    "changeflag": "data_change_flag",
    "change_flag": "data_change_flag",
    "label": "label",
    "class": "label",
    "target": "label",
    "category": "label",
}

# Exact class mapping matching Report Table 4.1
CLASS_NAMES = {
    0: "Normal Traffic",
    1: "DoS Attack",
    2: "Data Tampering",
    3: "Unauthorized Access",
    4: "Malware-related Activity",
}

CLASS_SHORT_NAMES = {
    0: "Normal",
    1: "DoS",
    2: "Tampering",
    3: "Unauthorized",
    4: "Malware",
}

CLASS_DESCRIPTIONS = {
    0: "Regular network communication between EVs, chargers, and management systems without malicious indicators.",
    1: "Excessive network requests or volumetric flood intended to disrupt EV charging station availability.",
    2: "Unauthorized modification or manipulation of transmitted telemetry or charging command data.",
    3: "Suspicious access attempts or repeated failed authentication logins without valid permission.",
    4: "Network traffic patterns associated with malicious software, C2 beacons, or anomalous payloads.",
}

CLASS_SEVERITY = {
    0: "Safe",
    1: "Critical",
    2: "High",
    3: "High",
    4: "Critical",
}

CLASS_COLORS = {
    0: "#10b981",  # Emerald
    1: "#f43f5e",  # Rose
    2: "#f59e0b",  # Amber
    3: "#8b5cf6",  # Violet
    4: "#06b6d4",  # Cyan
}

PROTOCOL_MAP = {
    1: "TCP (1)",
    2: "UDP (2)",
    3: "TLS/OCPP (3)",
    "tcp": 1,
    "udp": 2,
    "tls": 3,
    "ocpp": 3,
    "https": 1,
    "mqtt": 1,
    "icmp": 4,
}

# Exact model configuration matching Report Table 5.2.4
DEFAULT_MODEL_CONFIG = {
    "model": "Transformer Encoder",
    "encoder_layers": 2,
    "attention_heads": 4,
    "embedding_dim": 64,
    "batch_size": 32,
    "epochs": 20,
    "learning_rate": 0.001,
    "dropout": 0.1,
    "optimizer": "Adam",
    "num_classes": 5,
    "train_split": 0.8,
    "test_split": 0.2,
}

# Exact illustrative preset scenarios matching Report Table 5.2.2 & Table 5.4.5
PRESET_SCENARIOS = [
    {
        "id": "r1_normal",
        "title": "R1 · Normal Charging Flow",
        "expected": "Normal Traffic",
        "description": "Routine OCPP/HTTPS heartbeat and charging telemetry between EVSE and CSMS.",
        "features": {
            "flow_duration": 120,
            "protocol_code": 1,
            "source_port": 443,
            "dest_port": 5000,
            "packet_count": 25,
            "byte_count": 2500,
            "avg_packet_size": 100,
            "failed_auth_count": 0,
            "data_change_flag": 0,
        },
    },
    {
        "id": "r2_dos",
        "title": "R2 · DoS Flood Attack",
        "expected": "DoS Attack",
        "description": "Sudden surge of 5,000 packets (900,000 bytes) in a short 15s window disrupting availability.",
        "features": {
            "flow_duration": 15,
            "protocol_code": 1,
            "source_port": 8080,
            "dest_port": 443,
            "packet_count": 5000,
            "byte_count": 900000,
            "avg_packet_size": 180,
            "failed_auth_count": 0,
            "data_change_flag": 0,
        },
    },
    {
        "id": "r3_tampering",
        "title": "R3 · Data Tampering",
        "expected": "Data Tampering",
        "description": "Subtle traffic volume increase with suspected payload modification flag enabled (1).",
        "features": {
            "flow_duration": 90,
            "protocol_code": 2,
            "source_port": 5001,
            "dest_port": 443,
            "packet_count": 45,
            "byte_count": 4500,
            "avg_packet_size": 100,
            "failed_auth_count": 0,
            "data_change_flag": 1,
        },
    },
    {
        "id": "r4_unauth",
        "title": "R4 · Unauthorized Access",
        "expected": "Unauthorized Access",
        "description": "Repeated failed authentication attempts (8) targeting management/SSH port 22.",
        "features": {
            "flow_duration": 30,
            "protocol_code": 1,
            "source_port": 22,
            "dest_port": 5000,
            "packet_count": 10,
            "byte_count": 900,
            "avg_packet_size": 90,
            "failed_auth_count": 8,
            "data_change_flag": 0,
        },
    },
    {
        "id": "r5_malware",
        "title": "R5 · Malware Activity",
        "expected": "Malware-related Activity",
        "description": "Elevated UDP transfer (70 packets, 12,000 bytes, ~171 avg pkt) resembling C2 traffic.",
        "features": {
            "flow_duration": 45,
            "protocol_code": 2,
            "source_port": 8080,
            "dest_port": 443,
            "packet_count": 70,
            "byte_count": 12000,
            "avg_packet_size": 171,
            "failed_auth_count": 0,
            "data_change_flag": 0,
        },
    },
]

# Reference illustrative simulated values directly from Report Chapter 5.4 & Poster
REPORT_REFERENCE_METRICS = {
    "source_note": "Illustrative simulated values documented in Report Tables 5.4.1, 5.4.2, Figure 5.4.2, and Project Poster (not measured from live hardware).",
    "total_records": 5000,
    "train_records": 4000,
    "test_records": 1000,
    "correct_predictions": 977,
    "accuracy": 97.70,
    "precision_macro": 97.70,
    "recall_macro": 97.70,
    "f1_macro": 97.70,
    "confusion_matrix": [
        [198, 1, 1, 0, 0],
        [1, 195, 2, 1, 1],
        [1, 2, 194, 2, 1],
        [0, 1, 2, 195, 2],
        [0, 1, 2, 2, 195],
    ],
    "per_class": [
        {"class_id": 0, "name": "Normal Traffic", "precision": 99.00, "recall": 99.00, "f1": 99.00, "tp": 198, "fp": 2, "fn": 2, "tn": 798},
        {"class_id": 1, "name": "DoS Attack", "precision": 97.50, "recall": 97.50, "f1": 97.50, "tp": 195, "fp": 5, "fn": 5, "tn": 795},
        {"class_id": 2, "name": "Data Tampering", "precision": 96.52, "recall": 97.00, "f1": 96.76, "tp": 194, "fp": 7, "fn": 6, "tn": 793},
        {"class_id": 3, "name": "Unauthorized Access", "precision": 97.50, "recall": 97.50, "f1": 97.50, "tp": 195, "fp": 5, "fn": 5, "tn": 795},
        {"class_id": 4, "name": "Malware-related Activity", "precision": 97.99, "recall": 97.50, "f1": 97.74, "tp": 195, "fp": 4, "fn": 5, "tn": 796},
    ],
    "model_comparison": [
        {"model": "SVM", "accuracy": 88.0},
        {"model": "LSTM", "accuracy": 92.0},
        {"model": "CNN", "accuracy": 94.0},
        {"model": "Transformer (Report)", "accuracy": 97.5},
    ],
}

PROJECT_METADATA = {
    "title": "EVSE Guard AI",
    "subtitle": "Transformer-Based EV Charging Cyberattack Detection",
    "course": "Design Thinking & Innovation Course — II B.Tech. I Semester (2026–27)",
    "institution": "Vignan's Institute of Information Technology (Autonomous)",
    "department": "Department of Information Technology",
    "location": "Visakhapatnam – 530 049",
    "date": "November 2026",
    "guide": {
        "name": "Dr. K. K. Deepika",
        "role": "Associate Professor, VIIT",
    },
    "team": [
        {"regd": "25L31A1289", "name": "M. Jahnavi", "full_name": "Jahnavi Madireddy"},
        {"regd": "25L31A1290", "name": "M. Divya Sri", "full_name": "Mallarapu Divya Sri"},
        {"regd": "25L31A1292", "name": "M. Chanti", "full_name": "Marupilli Chanti"},
        {"regd": "25L31A12A3", "name": "Nagmah Sultana", "full_name": "Nagmah Sultana"},
        {"regd": "25L31A12A4", "name": "N. Yamini", "full_name": "Nakaraboyina Yamini"},
    ],
    "sdgs": [
        {"code": "SDG 7", "title": "Affordable and Clean Energy", "type": "Primary", "color": "#eab308"},
        {"code": "SDG 9", "title": "Industry, Innovation and Infrastructure", "type": "Secondary", "color": "#f97316"},
        {"code": "SDG 11", "title": "Sustainable Cities and Communities", "type": "Secondary", "color": "#f59e0b"},
        {"code": "SDG 3", "title": "Good Health and Well-being", "type": "Secondary", "color": "#10b981"},
    ],
    "tech_stack": [
        {"category": "Programming Language", "tool": "Python 3.10+ (running 3.15)"},
        {"category": "Frontend Technologies", "tool": "HTML5, CSS3, JavaScript ES6+"},
        {"category": "Deep Learning Framework", "tool": "PyTorch (Transformer Encoder)"},
        {"category": "Backend Framework", "tool": "FastAPI"},
        {"category": "Server", "tool": "Uvicorn"},
        {"category": "Database", "tool": "SQLite"},
        {"category": "Data Visualization", "tool": "Chart.js (offline bundle)"},
        {"category": "Template Engine", "tool": "Jinja2"},
        {"category": "File Upload Support", "tool": "python-multipart"},
        {"category": "Dataset Format", "tool": "CSV"},
    ],
    "references": [
        {"id": 1, "authors": "T. Nasr, S. Torabi, E. Bou-Harb, C. Fachkha, and C. Assi", "title": "Power jacking your station: In-depth security analysis of electric vehicle charging station management systems", "venue": "Computers & Security (Elsevier), vol. 112, Art. no. 102511, 2022", "doi": "10.1016/j.cose.2021.102511"},
        {"id": 2, "authors": "H. Jahangir, S. Lakshminarayana, and H. V. Poor", "title": "Charge manipulation attacks against smart electric vehicle charging stations and deep learning-based detection mechanisms", "venue": "IEEE Transactions on Smart Grid, vol. 15, no. 5, pp. 5182–5194, 2024", "doi": "10.1109/TSG.2024.3401090"},
        {"id": 3, "authors": "A. A. Shafee et al.", "title": "Detection of distributed denial of charge (DDoC) attacks using deep neural networks with vector embedding", "venue": "IEEE Access, vol. 11, pp. 75381–75397, 2023", "doi": "10.1109/ACCESS.2023.3296562"},
        {"id": 4, "authors": "M. Basnet and M. H. Ali", "title": "Deep learning-based intrusion detection system for electric vehicle charging station", "venue": "Proc. 2nd Int. Conf. Smart Power and Internet Energy Systems (SPIES), IEEE, 2020, pp. 408–413", "doi": "10.1109/SPIES48661.2020.9243152"},
        {"id": 5, "authors": "C. Joglekar, C. Eze, D. Xiang, and A. Monti", "title": "A hybrid intrusion detection system for electric vehicle charging infrastructure", "venue": "IEEE Internet of Things Journal, vol. 13, no. 21, Nov. 2026 (first page 49413)", "doi": ""},
        {"id": 6, "authors": "X. Han, S. Cui, S. Liu, C. Zhang, B. Jiang, and Z. Lu", "title": "Network intrusion detection based on n-gram frequency and timeaware transformer", "venue": "Computers & Security (Elsevier), vol. 128, Art. no. 103171, 2023", "doi": "10.1016/j.cose.2023.103171"},
        {"id": 7, "authors": "L. D. Manocchio, S. Layeghy, W. W. Lo, G. K. Kulatilleke, M. Sarhan, and M. Portmann", "title": "FlowTransformer: A transformer framework for flow-based network intrusion detection systems", "venue": "Expert Systems with Applications (Elsevier), vol. 241, Art. no. 122564, 2024", "doi": "10.1016/j.eswa.2023.122564"},
        {"id": 8, "authors": "A. Vaswani et al.", "title": "Attention is all you need", "venue": "Advances in Neural Information Processing Systems (NeurIPS), 2017", "doi": ""},
    ],
    "test_cases": [
        {"id": 1, "condition": "Normal network traffic", "expected": "Normal Traffic", "note": "Routine EVSE ↔ CSMS heartbeat"},
        {"id": 2, "condition": "Excessive network requests", "expected": "DoS Attack", "note": "High packet & byte burst"},
        {"id": 3, "condition": "Modified data traffic", "expected": "Data Tampering", "note": "Integrity flag triggered"},
        {"id": 4, "condition": "Repeated failed login attempts", "expected": "Unauthorized Access", "note": "Elevated failed_auth_count"},
        {"id": 5, "condition": "Malware-related traffic pattern", "expected": "Malware-related Activity", "note": "Anomalous packet/byte ratio"},
        {"id": 6, "condition": "Regular charging communication", "expected": "Normal Traffic", "note": "Expected OCPP telemetry"},
        {"id": 7, "condition": "Suspicious high-volume traffic", "expected": "DoS Attack", "note": "Short duration volumetric spike"},
        {"id": 8, "condition": "Unauthorized modification attempt", "expected": "Data Tampering", "note": "Payload alteration indicator"},
    ],
}
