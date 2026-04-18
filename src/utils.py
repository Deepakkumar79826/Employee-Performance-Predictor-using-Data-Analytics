import json
from pathlib import Path


def save_text_report(text: str, output_file: str):
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(text)


def load_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)
