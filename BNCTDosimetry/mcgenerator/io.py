import json
from typing import Dict


def load_materials(path: str) -> Dict:
    with open(path, 'r') as f:
        return json.load(f)


def load_material_colors(path: str) -> Dict:
    with open(path, 'r') as f:
        return json.load(f)
