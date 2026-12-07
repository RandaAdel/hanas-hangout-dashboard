"""Turn credentials.json into the TOML block Streamlit Cloud needs.

Run:  python make_secrets.py
Then open .streamlit/secrets.toml, copy everything, and paste it into
Streamlit Cloud -> your app -> Settings -> Secrets.
This file is git-ignored; do not share it.
"""
import json
from pathlib import Path

creds = json.loads(Path("credentials.json").read_text())
lines = ["[gcp_service_account]"]
for key, value in creds.items():
    lines.append(f"{key} = {json.dumps(value)}")
out = Path(".streamlit/secrets.toml")
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print(f"Wrote {out}. Paste its contents into Streamlit Cloud's Secrets box.")
