import os
import sys
import json
import argparse

# Dynamic path resolution to prevent ModuleNotFoundError
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine import CandidateFusionEngine
from src.config_parser import RuntimeConfigParser

def main():
    parser = argparse.ArgumentParser(
        description="Multi-Source Candidate Data Transformer CLI. Ingests, normalizes, deduplicates, and reshapes candidate profiles."
    )
    parser.add_argument(
        "--inputs",
        required=False,
        help="Path pointing to the batch directory containing candidate profile source files."
    )
    parser.add_argument(
        "--config",
        required=False,
        help="Path pointing to the JSON configuration file for dynamic output reshaping."
    )
    parser.add_argument(
        "--output",
        required=False,
        help="Optional path pointing to output JSON file. If not provided, prints output to stdout."
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch the visual Text User Interface (TUI) dashboard."
    )
    
    args = parser.parse_args()

    # Trigger TUI if requested or if required CLI arguments are missing
    if args.tui or not args.inputs or not args.config:
        print("Launching visual TUI Mode...", file=sys.stderr)
        try:
            from src.tui import CandidateTransformerTUI
            app = CandidateTransformerTUI()
            app.run()
        except Exception as e:
            print(f"Error launching TUI: {e}", file=sys.stderr)
            print("Usage: .venv/bin/python3 src/cli.py --inputs <folder> --config <config.json>", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    # 1. Validate paths
    if not os.path.exists(args.inputs):
        print(f"Error: Ingestion inputs folder '{args.inputs}' does not exist.", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(args.inputs):
        print(f"Error: Ingestion inputs path '{args.inputs}' is not a directory.", file=sys.stderr)
        sys.exit(1)
        
    if not os.path.exists(args.config):
        print(f"Error: Configuration file '{args.config}' does not exist.", file=sys.stderr)
        sys.exit(1)
        
    # 2. Parse configuration
    try:
        config_parser = RuntimeConfigParser(args.config)
    except json.JSONDecodeError as je:
        print(f"Error: Failed to parse configuration file '{args.config}' as valid JSON. Details: {je}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: Unexpected issue reading configuration file: {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Initialize engine and run fusion
    engine = CandidateFusionEngine()
    try:
        fused_profiles = engine.process_batch_folder(args.inputs)
    except Exception as e:
        print(f"Critical Ingestion Error: {e}", file=sys.stderr)
        sys.exit(1)

    # 4. Reshape outputs based on configuration
    try:
        reshaped_profiles = config_parser.reshape_candidates(fused_profiles)
    except ValueError as ve:
        # e.g., missing field interceptor raised an "error"
        print(f"Configuration Violation Error: {ve}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Reshaping Error: Failed to format candidate outputs. Details: {e}", file=sys.stderr)
        sys.exit(1)

    # 5. Output results
    serialized = json.dumps(reshaped_profiles, indent=2)
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as out_f:
                out_f.write(serialized)
            print(f"Successfully wrote {len(reshaped_profiles)} normalized candidate records to '{args.output}'.", file=sys.stderr)
        except Exception as e:
            print(f"Error: Failed to write output file: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print(serialized)

if __name__ == "__main__":
    main()
