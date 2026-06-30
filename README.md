# Multi-Source Candidate Data Transformer

A Python-based **Text User Interface (TUI)** application for transforming, aligning, and standardizing candidate profile data from multiple sources using Large Language Models (LLMs).

---

# Table of Contents

* Overview
* Features
* Project Structure
* Prerequisites
* Installation

  * Linux/macOS
  * Windows
* Configuration
* Running the Application
* Usage
* Troubleshooting
* Contributing

---

# Overview

The **Multi-Source Candidate Data Transformer** consolidates candidate information from multiple data sources into a unified profile. It leverages LLM-powered extraction and alignment to intelligently identify, normalize, and merge candidate attributes while providing an interactive Text User Interface (TUI).

The application is designed to be configurable, allowing users to define transformation behavior through a JSON configuration file without modifying source code.

---

# Features

* Interactive Text User Interface (TUI)
* Multi-source candidate profile transformation
* LLM-powered data extraction
* Intelligent attribute alignment
* Configurable transformation rules
* Support for multiple LLM models
* Runtime configuration using `config.json`
* Cross-platform support (Windows, Linux, macOS)

---

# Prerequisites

Before installing the application, ensure the following are available:

* Python **3.10** or later
* pip (comes with Python)
* Git *(optional, for cloning the repository)*

Verify your installation:

```bash
python --version
```

or

```bash
python3 --version
```

---

# Installation

## Linux / macOS

### 1. Clone the Repository

```bash
git clone <repository_url>
cd EightFold
```

Alternatively, navigate to the existing project directory.

---

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

---

### 3. Activate the Virtual Environment

```bash
source .venv/bin/activate
```

The terminal prompt should now display:

```
(.venv)
```

---

### 4. Install Dependencies

Upgrade pip:

```bash
pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

---

### 5. Launch the Application

```bash
PYTHONPATH=. python3 src/cli.py --tui
```

---

# Windows Installation

### 1. Clone the Repository

```powershell
git clone <repository_url>
cd EightFold
```

Alternatively, open the project folder manually.

---

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

---

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\activate
```

Successful activation displays:

```
(.venv)
```

> **PowerShell Note**
>
> If script execution is disabled, run:
>
> ```powershell
> Set-ExecutionPolicy Unrestricted -Scope CurrentUser
> ```
>
> Then activate the virtual environment again.

---

### 4. Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install required packages:

```powershell
pip install -r requirements.txt
```

---

### 5. Launch the Application

```powershell
set PYTHONPATH=.
python src/cli.py --tui
```

---

# Configuration

When launching the application for the first time, navigate to the **API Settings** tab and configure the following:

| Setting             | Description                                                       |
| ------------------- | ----------------------------------------------------------------- |
| **LLM API Key**     | Required for the `ExtractorAgent` and `AlignmentAgent`            |
| **Model Selection** | Choose the LLM model (e.g., `gemini-1.5-flash`, `gemini-1.5-pro`) |

---

## Runtime Configuration

Application behavior can be customized through the `config.json` file.

Typical configurable options include:

* Candidate reshaping attributes
* Missing data handling
* Transformation behavior
* Alignment settings
* Other runtime parameters

No source code changes are required to modify these settings.

---

# Running the Application

After completing the installation:

### Linux/macOS

```bash
PYTHONPATH=. python3 src/cli.py --tui
```

### Windows

```powershell
set PYTHONPATH=.
python src/cli.py --tui
```

---

# Usage

1. Launch the application.
2. Open the **API Settings** tab.
3. Enter your LLM API Key.
4. Select the desired LLM model.
5. Configure transformation behavior in `config.json` if required.
6. Load candidate data from supported sources.
7. Execute the transformation process.
8. Review the unified candidate profile.

---

# Troubleshooting

### Virtual environment activation fails

Ensure the virtual environment has been created successfully:

```bash
python -m venv .venv
```

---

### ModuleNotFoundError

Verify all dependencies are installed:

```bash
pip install -r requirements.txt
```

---

### Python version issue

Check the installed version:

```bash
python --version
```

Python **3.10+** is required.

---

### LLM features are unavailable

Verify:

* API key is configured correctly.
* A supported model has been selected.
* Internet connectivity is available.

---

# Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Submit a pull request.

---

**Developed for the Multi-Source Candidate Data Transformer project.**
