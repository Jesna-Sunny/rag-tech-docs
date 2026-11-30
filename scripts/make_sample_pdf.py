"""Generate a small, fictional technical datasheet PDF for demos, tests and evaluation.

python scripts/make_sample_pdf.py docs/sample_datasheet.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

PAGES = [
    (
        "XR-500 Converter Cooling Unit - Datasheet (fictional sample)",
        "Overview\n"
        "The XR-500 is a closed-loop water cooling unit for power electronic valves. "
        "It removes heat from thyristor modules and keeps the coolant conductivity low "
        "to avoid leakage currents.\n\n"
        "Rated cooling capacity: 450 kW at 35 degC ambient temperature.\n"
        "Coolant: deionised water with 30 percent glycol.\n"
        "Nominal coolant flow: 1200 litres per minute.",
    ),
    (
        "Operating limits",
        "The maximum coolant inlet temperature is 45 degC. Above 48 degC the unit raises "
        "a trip signal to the control system.\n\n"
        "Coolant conductivity must stay below 0.5 microsiemens per centimetre. "
        "The ion exchanger cartridge must be replaced when conductivity exceeds this limit.\n\n"
        "Ambient operating range: -25 degC to +40 degC.",
    ),
    (
        "Maintenance",
        "Pumps are redundant (2 x 100 percent). The standby pump is tested automatically every 7 days.\n\n"
        "Replace the fine filters every 12 months or when the differential pressure exceeds 1.2 bar.\n\n"
        "Inspect fan bearings every 6 months. Expected fan bearing lifetime is 50000 operating hours.",
    ),
]


def make_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for title, body in PAGES:
        page = doc.new_page()
        page.insert_text((56, 72), title, fontsize=15)
        page.insert_textbox(pymupdf.Rect(56, 96, 540, 780), body, fontsize=11)
    doc.save(path)
    doc.close()
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/sample_datasheet.pdf")
    print(f"Wrote {make_pdf(out)}")
