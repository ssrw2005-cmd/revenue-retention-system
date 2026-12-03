from pathlib import Path

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def _parse_scalar(val: str):
    val = val.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _simple_yaml_load(text: str) -> dict:
    root = {}
    section = None
    list_key = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and stripped.endswith(":"):
            section = stripped[:-1]
            root[section] = {}
            list_key = None
        elif indent == 2 and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            if not v:
                root[section][k] = []
                list_key = k
            else:
                root[section][k] = _parse_scalar(v)
                list_key = None
        elif indent >= 4 and stripped.startswith("- ") and section and list_key:
            root[section][list_key].append(_parse_scalar(stripped[2:]))
    return root


def load_config(config_path: str = "config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    text = path.read_text(encoding="utf-8")
    if HAS_YAML:
        return yaml.safe_load(text)
    return _simple_yaml_load(text)
