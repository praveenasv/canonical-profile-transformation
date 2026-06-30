import re
import json
from typing import Dict, Any, List, Optional

def get_by_path(data: Any, path: str) -> Any:
    """
    Resolves deep paths using dot and index notation.
    E.g. get_by_path(cand, "location.country") -> "US"
    E.g. get_by_path(cand, "emails[0]") -> "john@example.com"
    E.g. get_by_path(cand, "skills[0].name") -> "Python"
    """
    tokens = []
    # Tokenize word characters or digits inside brackets
    for item in re.finditer(r"(\w+)|\[(\d+)\]", path):
        word, idx = item.groups()
        if word is not None:
            tokens.append(word)
        elif idx is not None:
            tokens.append(int(idx))
            
    current = data
    for token in tokens:
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list) and isinstance(token, int):
            if 0 <= token < len(current):
                current = current[token]
            else:
                return None
        else:
            return None
    return current

class RuntimeConfigParser:
    def __init__(self, config_path: Optional[str] = None):
        self.config: Dict[str, Any] = {}
        if config_path:
            self.load_config(config_path)

    def load_config(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def reshape_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Applies subset selection, remapping, toggling, and missing intercepts
        to the list of candidates based on the loaded config.
        """
        reshaped = []
        for cand in candidates:
            res = self.reshape_single_candidate(cand)
            if res is not None:
                reshaped.append(res)
        return reshaped

    def reshape_single_candidate(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        
        # Start with all original canonical fields
        # (Allows mapping to extend or overwrite)
        for k, v in cand.items():
            # Deep copy dicts/lists to avoid altering original fused memory
            if isinstance(v, (dict, list)):
                result[k] = json.loads(json.dumps(v))
            else:
                result[k] = v

        # Apply Field Remapping
        mappings = self.config.get("mappings")
        mapped_keys = set()
        if isinstance(mappings, dict):
            for src_path, dest_key in mappings.items():
                val = get_by_path(cand, src_path)
                result[dest_key] = val
                mapped_keys.add(dest_key)
                
        # Apply Metadata Toggling
        show_provenance = self.config.get("show_provenance", True)
        if not show_provenance and "provenance" in result:
            del result["provenance"]
            
        show_overall_confidence = self.config.get("show_overall_confidence", True)
        if not show_overall_confidence and "overall_confidence" in result:
            del result["overall_confidence"]

        # Apply Subset Selection (Inclusion / Exclusion)
        include = self.config.get("include")
        exclude = self.config.get("exclude")
        
        # Filter keys
        if isinstance(include, list) and len(include) > 0:
            # Only keep keys in inclusion list
            include_set = set(include)
            keys_to_delete = [k for k in result.keys() if k not in include_set]
            for k in keys_to_delete:
                del result[k]
                
        if isinstance(exclude, list) and len(exclude) > 0:
            for k in exclude:
                if k in result:
                    del result[k]

        # Apply Missing Field Interceptors
        # Check all keys currently remaining in the output dictionary
        on_missing = self.config.get("on_missing", "null") # default to null
        
        # Determine if a value is considered missing (None, empty string, or empty list)
        def is_missing(val: Any) -> bool:
            if val is None:
                return True
            if isinstance(val, str) and val.strip() == "":
                return True
            if isinstance(val, (list, dict)) and len(val) == 0:
                return True
            return False

        keys_to_process = list(result.keys())
        for k in keys_to_process:
            if is_missing(result[k]):
                if on_missing == "omit":
                    del result[k]
                elif on_missing == "error":
                    raise ValueError(f"Application error: Schema field '{k}' is missing or empty.")
                else: # "null"
                    result[k] = None

        return result
