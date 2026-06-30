import os
import json
import sys

# Dynamic path resolution to prevent ModuleNotFoundError
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Dict, Any, List

from textual.app import App, ComposeResult
from textual.widgets import (
    Header,
    Footer,
    Input,
    Button,
    Select,
    Label,
    OptionList,
    Markdown,
    TabbedContent,
    TabPane,
    RichLog,
)
from textual.containers import Container, Horizontal, Vertical
from textual.worker import get_current_worker

from src.engine import CandidateFusionEngine
from src.config_parser import RuntimeConfigParser

# Setup path for persistent application data configuration
CONFIG_DIR = "/home/kathir/.gemini/antigravity"
CONFIG_FILE = os.path.join(CONFIG_DIR, "eightfold_api_config.json")

def load_tui_config() -> dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"gemini_api_key": "", "gemini_model": "gemini-1.5-flash"}

def save_tui_config(api_key: str, model: str):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump({"gemini_api_key": api_key, "gemini_model": model}, f)


class CandidateTransformerTUI(App):
    """A Text User Interface for the Multi-Source Candidate Data Transformer."""

    CSS = """
    Screen {
        background: #0f172a;
    }
    
    Header {
        background: #1e1b4b;
        color: #e2e8f0;
        text-align: center;
        height: 3;
        border-bottom: double #4f46e5;
    }
    
    Footer {
        background: #0f172a;
        color: #94a3b8;
    }
    
    TabbedContent {
        margin: 1 2;
    }
    
    TabPane {
        padding: 1 2;
        background: #1e293b;
        border: solid #334155;
    }
    
    .label-title {
        text-style: bold;
        color: #818cf8;
        margin-top: 1;
        margin-bottom: 1;
    }
    
    .label-desc {
        color: #94a3b8;
        margin-bottom: 1;
    }
    
    .settings-input {
        margin-bottom: 2;
        border: solid #4f46e5;
    }
    
    .btn-action {
        background: #4f46e5;
        color: white;
        margin-top: 1;
        width: 100%;
    }
    
    .btn-action:hover {
        background: #6366f1;
        color: white;
    }

    #inputs-horizontal {
        height: auto;
        margin-bottom: 1;
    }
    
    #inputs-dir-col {
        width: 50%;
        margin-right: 2;
    }
    
    #inputs-cfg-col {
        width: 50%;
    }

    #candidates-container {
        height: 1fr;
    }

    #candidates-list {
        width: 30%;
        min-width: 20;
        border-right: solid #334155;
    }

    #candidate-details {
        width: 70%;
        padding: 0 2;
        overflow-y: auto;
    }

    .btn-export {
        background: #065f46;
        color: white;
        margin-top: 1;
        width: 100%;
    }

    .btn-export:hover {
        background: #10b981;
        color: white;
    }
    
    #log-console {
        height: 12;
        background: #020617;
        border: solid #334155;
        color: #10b981;
        margin-top: 1;
    }
    
    #candidates-container {
        height: 100%;
        min-height: 20;
    }

    #candidates-list {
        width: 30%;
        height: 100%;
        min-width: 20;
        border-right: solid #334155;
    }

    #candidate-details {
        width: 70%;
        height: 100%;
        padding: 0 2;
        overflow-y: scroll;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit Application"),
        ("r", "run_pipeline", "Run Pipeline"),
        ("c", "configure", "Configure API")
    ]

    def __init__(self):
        super().__init__()
        self.tui_config = load_tui_config()
        self.fused_candidates: List[Dict[str, Any]] = []
        self.reshaped_candidates: List[Dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        
        with TabbedContent(initial="pipeline"):
            # Tab 1: Pipeline execution
            with TabPane("Pipeline Control", id="pipeline"):
                yield Label("Multi-Source Ingestion & Fusion Pipeline", classes="label-title")
                yield Label("Ingest messy profiles from files, normalize them programmatically, and resolve conflicts using multi-agent rules.", classes="label-desc")
                
                with Horizontal(id="inputs-horizontal"):
                    with Vertical(id="inputs-dir-col"):
                        yield Label("Batch Inputs Directory:")
                        yield Input(value="example_inputs", placeholder="Path to input files folder", id="inputs-path")
                    with Vertical(id="inputs-cfg-col"):
                        yield Label("Dynamic JSON Configuration:")
                        yield Input(value="config.json", placeholder="Path to config.json", id="config-path")
                        
                yield Button("Process & Transform Batch", id="btn-process", classes="btn-action")
                yield Label("Ingestion Real-time Agent Logs:", classes="label-title")
                yield RichLog(id="log-console", max_lines=500, highlight=True)

            # Tab 2: Candidate Viewer
            with TabPane("Candidates Explorer", id="explorer"):
                yield Button("⬇  Export Selected Candidate to PDF", id="btn-export-pdf", classes="btn-export")
                with Horizontal(id="candidates-container"):
                    yield OptionList(id="candidates-list")
                    yield Markdown(id="candidate-details")

            # Tab 3: API Configuration & Settings
            with TabPane("API Settings", id="settings"):
                yield Label("AI LLM Model Selection", classes="label-title")
                yield Label("Choose the model used by the Extractor and Alignment agents to parse documents and resolve attributes.", classes="label-desc")
                
                models = [
                    ("Gemini 1.5 Flash (Recommended)", "gemini-1.5-flash"),
                    ("Gemini 1.5 Pro", "gemini-1.5-pro"),
                    ("Gemini 2.0 Flash", "gemini-2.0-flash")
                ]
                yield Select(models, value=self.tui_config.get("gemini_model", "gemini-1.5-flash"), id="model-select")
                
                yield Label("Gemini API Authorization Key", classes="label-title")
                yield Label("Key is stored locally in ~/.gemini/antigravity/eightfold_api_config.json. If blank, local heuristic engines are used.", classes="label-desc")
                yield Input(
                    value=self.tui_config.get("gemini_api_key", ""),
                    placeholder="Enter your GEMINI_API_KEY",
                    password=True,
                    id="api-key-input",
                    classes="settings-input"
                )
                
                yield Button("Save API Credentials", id="btn-save-settings", classes="btn-action")

        yield Footer()

    def on_mount(self) -> None:
        self.title = "Antigravity candidate Data Transformer"
        self.query_one("#log-console", RichLog).write("TUI system mounted. Press 'Run Pipeline' or configure API settings to start.")
        # Load API keys to environment variables immediately
        api_key = self.tui_config.get("gemini_api_key")
        model = self.tui_config.get("gemini_model", "gemini-1.5-flash")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            os.environ["GEMINI_MODEL"] = model

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "btn-save-settings":
            self.action_configure()
        elif button_id == "btn-process":
            self.action_run_pipeline()
        elif button_id == "btn-export-pdf":
            self.action_export_pdf()

    def action_configure(self) -> None:
        """Saves settings configuration entered by the user."""
        api_key = self.query_one("#api-key-input", Input).value.strip()
        model = self.query_one("#model-select", Select).value
        
        save_tui_config(api_key, model)
        self.tui_config = {"gemini_api_key": api_key, "gemini_model": model}
        
        # Update process environment variables
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            os.environ["GEMINI_MODEL"] = model
            self.notify("API Credentials Saved and Loaded successfully!")
        else:
            if "GEMINI_API_KEY" in os.environ:
                del os.environ["GEMINI_API_KEY"]
            self.notify("API Credentials cleared. Local rule heuristics will be used.")

    def action_run_pipeline(self) -> None:
        """Starts background pipeline processing worker to keep TUI responsive."""
        inputs_dir = self.query_one("#inputs-path", Input).value.strip()
        config_path = self.query_one("#config-path", Input).value.strip()
        
        log_widget = self.query_one("#log-console", RichLog)
        log_widget.clear()
        log_widget.write("[System] Starting background pipeline worker...")
        
        # Run pipeline asynchronously using Textual's worker
        self.run_worker(self._run_pipeline_task(inputs_dir, config_path), thread=True)

    async def _run_pipeline_task(self, inputs_dir: str, config_path: str) -> None:
        log_widget = self.query_one("#log-console", RichLog)
        
        # Validate folders
        if not os.path.isdir(inputs_dir):
            log_widget.write(f"[Error] Directory '{inputs_dir}' does not exist.")
            return
        if not os.path.isfile(config_path):
            log_widget.write(f"[Error] Configuration file '{config_path}' does not exist.")
            return
            
        try:
            # 1. Ingest files
            log_widget.write(f"[Ingestion] Scanning batch folder: {inputs_dir}")
            engine = CandidateFusionEngine()
            
            # Capture console stdout/stderr logs and pipe them into the TUI log panel
            # We'll temporarily mock print by redirecting stdout to see logs
            class LogRedirector:
                def write(self, text):
                    t = text.strip()
                    if t:
                        log_widget.write(t)
                def flush(self):
                    pass
            
            old_stdout = sys.stdout
            sys.stdout = LogRedirector()
            
            try:
                fused_cands = engine.process_batch_folder(inputs_dir)
            finally:
                sys.stdout = old_stdout
                
            self.fused_candidates = fused_cands
            log_widget.write(f"[Fusion] Completed. Got {len(fused_cands)} consolidated candidate profiles.")
            
            # 2. Reshape profiles
            log_widget.write(f"[Reshaper] Parsing configuration: {config_path}")
            cfg_parser = RuntimeConfigParser(config_path)
            reshaped_cands = cfg_parser.reshape_candidates(fused_cands)
            self.reshaped_candidates = reshaped_cands
            log_widget.write(f"[System] Reshaped outputs successfully.")
            
            # 3. Update candidate OptionList in viewer and switch to explorer tab
            self.call_after_refresh(self._populate_candidates_list)
            self.call_after_refresh(self._switch_to_explorer)
            self.notify("Candidate fusion completed successfully!")

        except Exception as e:
            import traceback
            log_widget.write(f"[Error] Pipeline failure: {e}")
            log_widget.write(traceback.format_exc())
            self.notify("Pipeline crashed. Check logs for details.", severity="error")

    def _switch_to_explorer(self) -> None:
        """Switch the active tab to the Candidates Explorer after pipeline completes."""
        try:
            self.query_one(TabbedContent).active = "explorer"
        except Exception:
            pass

    def _populate_candidates_list(self) -> None:
        cand_list = self.query_one("#candidates-list", OptionList)
        cand_list.clear_options()

        if not self.fused_candidates:
            cand_list.add_option("No candidates processed.")
            self._update_candidate_details(-1)
            return

        for cand in self.fused_candidates:
            name = cand.get("full_name") or "Unnamed Candidate"
            conf = cand.get("overall_confidence", 0.0) * 100
            sources = {p.get("source") for p in cand.get("provenance", []) if p.get("source")}
            sources_count = len(sources) or 1
            display_text = f"{name}  [Trust {conf:.0f}% · {sources_count} file(s)]"
            cand_list.add_option(display_text)

        # Auto-select and display the first candidate
        cand_list.highlighted = 0
        self._update_candidate_details(0)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Triggered when user navigates up/down the candidate list."""
        idx = event.option_index
        if self.fused_candidates and idx is not None and idx < len(self.fused_candidates):
            self._update_candidate_details(idx)

    def _update_candidate_details(self, index: int) -> None:
        details_widget = self.query_one("#candidate-details", Markdown)

        if not self.fused_candidates or index < 0 or index >= len(self.fused_candidates):
            details_widget.update("*No candidate data yet. Run the pipeline from the Pipeline Control tab.*")
            return
            
        cand = self.fused_candidates[index]
        reshaped = self.reshaped_candidates[index] if index < len(self.reshaped_candidates) else {}
        
        # Build a beautiful, styled Markdown report
        # Gauge calculation
        conf_ratio = cand.get("overall_confidence", 0.0)
        filled_bars = int(conf_ratio * 10)
        gauge = "█" * filled_bars + "░" * (10 - filled_bars)
        
        md_content = f"""# {cand.get('full_name') or 'Unnamed Candidate'}

### Ingestion Confidence Meter
**`[{gauge}] {conf_ratio * 100:.1f}% Trust Rating`**

---

### Contact Info
- **Emails**: {", ".join(cand.get('emails', [])) or 'None'}
- **Phones**: {", ".join(cand.get('phones', [])) or 'None'}
- **Location**: `{cand.get('location', {}).get('city') or 'Null'}, {cand.get('location', {}).get('region') or 'Null'}, {cand.get('location', {}).get('country') or 'Null'}`
- **Headline**: {cand.get('headline') or 'None'}
- **Years of Experience**: {cand.get('years_experience') if cand.get('years_experience') is not None else 'None'}

### Links & Portfolios
- **LinkedIn**: {cand.get('links', {}).get('linkedin') or 'None'}
- **GitHub**: {cand.get('links', {}).get('github') or 'None'}
- **Portfolio**: {cand.get('links', {}).get('portfolio') or 'None'}
- **Other Extracted Links**: {", ".join(cand.get('links', {}).get('other', [])) or 'None'}

---

### Canonical Skills Inventory
| Skill Name | Self-Assessed Confidence | Contributing Files |
|:---|:---|:---|
"""
        skills_list = cand.get("skills") or []
        if not skills_list:
            md_content += "| No skills identified | - | - |\n"
        for s in skills_list:
            md_content += f"| **{s.get('name')}** | `{s.get('confidence') * 100:.0f}%` | {', '.join(s.get('sources', []))} |\n"
            
        md_content += """
---

### Experience Timeline History
"""
        exp_list = cand.get("experience") or []
        if not exp_list:
            md_content += "- No experience timeline mapped.\n"
        for exp in exp_list:
            md_content += f"""#### {exp.get('title')} at **{exp.get('company')}**
*Period: `{exp.get('start')} to {exp.get('end') or 'Present'}`*
> {exp.get('summary') or 'No description provided.'}

"""

        md_content += """
---

### Academic Education Background
"""
        edu_list = cand.get("education") or []
        if not edu_list:
            md_content += "- No education background mapped.\n"
        for edu in edu_list:
            md_content += f"- **{edu.get('degree') or 'Degree'}** in *{edu.get('field') or 'Field'}* from **{edu.get('institution')}** (Graduation: `{edu.get('end_year') or 'N/A'}`)\n"

        md_content += """
---

### Field Ingestion Provenance (Traceability Log)
| Target Field | Winning File | Orchestration Method |
|:---|:---|:---|
"""
        prov_list = cand.get("provenance") or []
        for prov in prov_list:
            md_content += f"| `{prov.get('field')}` | `{prov.get('source')}` | `{prov.get('method')}` |\n"
            
        md_content += """
---

### Output Config Reshaped View (JSON)
```json
""" + json.dumps(reshaped, indent=2) + """
```
"""
        
        details_widget.update(md_content)

    def action_export_pdf(self) -> None:
        """Export the currently selected candidate to a PDF report."""
        cand_list = self.query_one("#candidates-list", OptionList)
        index = cand_list.highlighted

        if index is None or not self.fused_candidates or index >= len(self.fused_candidates):
            self.notify("No candidate selected. Please run the pipeline first.", severity="warning")
            return

        cand = self.fused_candidates[index]
        name = (cand.get("full_name") or "candidate").replace(" ", "_").lower()
        cid  = (cand.get("candidate_id") or "unknown")[:8]
        out_dir = os.path.join(os.getcwd(), "output_pdfs")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{name}_{cid}.pdf")

        try:
            from src.pdf_exporter import export_candidate_to_pdf
            export_candidate_to_pdf(cand, out_path)
            self.notify(f"PDF saved → {out_path}")
            # Log to pipeline console
            try:
                self.query_one("#log-console", RichLog).write(f"[Export] PDF exported to: {out_path}")
            except Exception:
                pass
        except Exception as e:
            self.notify(f"PDF export failed: {e}", severity="error")


if __name__ == "__main__":
    app = CandidateTransformerTUI()
    app.run()
