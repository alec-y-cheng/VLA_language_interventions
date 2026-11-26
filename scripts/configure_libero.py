import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
base = root / "external/LIBERO/libero/libero"
if not base.is_dir():
    raise SystemExit("Run ./scripts/bootstrap.sh first")
config_dir = root / ".libero-evaluation"
config_dir.mkdir(exist_ok=True)
datasets = root / "data/libero"
datasets.mkdir(parents=True, exist_ok=True)
config = {
    "benchmark_root": str(base),
    "bddl_files": str(base / "bddl_files"),
    "init_states": str(base / "init_files"),
    "assets": str(base / "assets"),
    "datasets": str(datasets),
}

(config_dir / "config.yaml").write_text(json.dumps(config, indent=2) + "\n")
print(f'export LIBERO_CONFIG_PATH="{config_dir}"')
