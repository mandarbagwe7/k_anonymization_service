# K-Anonymity as a Service: Implementation and Comparative Analysis on Sensitive Datasets

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/flask-2.0%2B-green)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)
![Last Commit](https://img.shields.io/github/last-commit/mandarbagwe7/k-anonymity-service)

This repository contains the implementation of a **K-Anonymity anonymization service**, designed as part of a Master's thesis project at University College Cork.  
The service enables users to upload datasets, configure quasi-identifiers and sensitive attributes, and apply **k-anonymization** with different `k` values.  
It evaluates results using standard **privacy–utility quality metrics** and provides downloadable anonymized datasets.

---

## ✨ Features
- **User Interface**  
  - Upload CSV datasets via a simple web interface.  
  - Configure quasi-identifiers, sensitive attributes, and column types.  
  - Specify multiple `k` values (e.g., 3, 5, 10) in one run.  

- **K-Anonymization Algorithm**  
  - Partitioning based on Mondrian-inspired recursive splitting.  
  - Generalization and suppression of quasi-identifiers.  
  - Support for categorical and numerical attributes.  

- **Evaluation Metrics**  
  - **Discernibility Metric (DM)** – measures re-identification risk.  
  - **Average Equivalence Class Size (AECS)** – measures group size balance.  
  - **Normalized Certainty Penalty (NCP)** – quantifies information loss.  

- **Outputs**  
  - Per-`k` anonymized dataset downloads (CSV).  
  - Quality metrics displayed in summary tables.  
  - Line plots visualizing privacy–utility trade-offs.  
  - Bulk ZIP download of all results.

---

## 🛠️ Tech Stack
- **Backend:** Python, Pandas  
- **Frontend:** Flask, HTML, Bootstrap  
- **Visualization:** Matplotlib  
- **Deployment:** Localhost (can be extended to Docker/Cloud)  

---

## 📂 Repository Structure
```
├── app.py               # Main Flask application
├── csv/                 # Sample CSV datasets
│ ├── insurance.csv      # Kaggle Insurance dataset (demographics + charges)
│ └── patients.csv       # Synthetic Synthea healthcare dataset
├── kanonymization/      # Core anonymization logic
│ ├── init.py            # Marks this folder as a Python package
│ └── kanonymity.py      # Implementation of K-Anonymity (partitioning, generalization, suppression, and metrics)
├── templates/           # HTML templates for UI
│ ├── results.html       # Results page (anonymized data + metrics + charts)
│ └── upload.html        # Upload page (CSV selection + config options)
├── requirements.txt     # Python dependencies
├── setup.sh             # Setup script (install/run)
└── README.md            # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/mandarbagwe7/k-anonymity-service.git
cd k-anonymity-service
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Service
```bash
python app.py
```
Then open your browser at: `http://127.0.0.1:5000/`

---

## 📊 Example Datasets
- **Synthea Synthetic Healthcare Dataset** – [Synthea Project](https://synthetichealth.github.io/synthea/)  
- **Insurance Dataset** – [Kaggle Medical Cost Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)  

---

## 📖 Thesis Reference
This work is part of the dissertation:  
**“K-Anonymity as a Service: Implementation and Comparative Analysis on Sensitive Datasets”**  
University College Cork, MSc Data Science & Analytics, 2025.

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome. Feel free to fork this repo and submit pull requests.

---

## 📜 License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
