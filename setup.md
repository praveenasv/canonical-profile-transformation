# Multi-Source Candidate Data Transformer: Setup Guide

Follow these instructions to set up the project on either **Windows** or **Linux/macOS**.

## Prerequisites
- **Python 3.10+** must be installed on your system.
- Git (optional, for cloning the repository).

---

## 🐧 Linux / macOS Setup

**1. Clone the repository (or navigate to the project folder)**
```bash
git clone <repository_url>
cd EightFold
```

**2. Create a Virtual Environment**
It is highly recommended to use a virtual environment to isolate dependencies.
```bash
python3 -m venv .venv
```

**3. Activate the Virtual Environment**
```bash
source .venv/bin/activate
```
*(Your terminal prompt should now show `(.venv)`)*

**4. Install Dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**5. Run the Application**
Launch the Text User Interface (TUI):
```bash
PYTHONPATH=. python3 src/cli.py --tui
```

---

## 🪟 Windows Setup

**1. Clone the repository (or navigate to the project folder)**
Open **PowerShell** or **Command Prompt** and run:
```powershell
git clone <repository_url>
cd EightFold
```

**2. Create a Virtual Environment**
```powershell
python -m venv .venv
```

**3. Activate the Virtual Environment**
```powershell
.\.venv\Scripts\activate
```
*(Your terminal prompt should now show `(.venv)`. If you get a script execution policy error in PowerShell, run `Set-ExecutionPolicy Unrestricted -Scope CurrentUser` first.)*

**4. Install Dependencies**
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Run the Application**
Launch the Text User Interface (TUI):
```powershell
set PYTHONPATH=.
python src/cli.py --tui
```

---

## Configuration

When running the TUI for the first time, navigate to the **API Settings** tab to configure:
- **LLM API Key** (Required for the `ExtractorAgent` and `AlignmentAgent`)
- **Model Selection** (e.g., `gemini-1.5-flash` or `gemini-1.5-pro`)

All runtime configurations (like reshaper attributes or missing data behaviors) can be defined inside `config.json`.
