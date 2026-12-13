#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then
    echo "Run install.sh first."
    exit 1
fi
venv/bin/python -c 'import PySide6.QtWidgets, psutil' 2>/dev/null || venv/bin/python -m pip install -r requirements-desktop.txt
exec venv/bin/python desktop.py
