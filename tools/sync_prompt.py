import json
import subprocess
import sys
import tempfile
from pathlib import Path

JSON_LINE = "\nReturn ONLY a JSON object matching this JSON Schema, no other text:\n"


def extract(worker: Path) -> tuple[str, dict]:
    src = worker.read_text(encoding="utf-8") + "\nexport { SYSTEM as __SYSTEM, SCHEMA as __SCHEMA };\n"
    with tempfile.TemporaryDirectory() as d:
        mod = Path(d) / "worker.mjs"
        mod.write_text(src, encoding="utf-8")
        script = f"const m = await import({json.dumps(mod.as_uri())}); console.log(JSON.stringify([m.__SYSTEM, m.__SCHEMA]));"
        out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    system, schema = json.loads(out.stdout)
    return system, schema


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: python tools/sync_prompt.py <worker.js> <output prompt file> [text to remove ...]")
        return 2
    system, schema = extract(Path(sys.argv[1]))
    for line in sys.argv[3:]:
        system = system.replace(line, "")
    prompt = system + JSON_LINE + json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    Path(sys.argv[2]).write_text(prompt, encoding="utf-8")
    print(f"wrote {sys.argv[2]} ({len(prompt)} chars) from {sys.argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
