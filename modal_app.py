"""Modal app for agentdojo-kit (placeholder; the volume, image and entrypoints arrive in phase 6).

Kept importable with only `modal` installed: anything needing agentdojo/pandas is imported inside
remote functions, so CI's "modal_app imports" step guards that property from day one.
"""

from __future__ import annotations

import os

import modal

APP_NAME = os.environ.get("AGENTDOJO_KIT_APP", "agentdojo-kit")

app = modal.App(APP_NAME)
