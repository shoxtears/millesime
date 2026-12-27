"""Write the API's OpenAPI document, without a server or a database connection."""

import json
import sys
from pathlib import Path

from millesime.api.__main__ import build_app
from millesime.api.settings import ApiSettings
from millesime.config import Settings

app = build_app(Settings.load(), ApiSettings())
Path(sys.argv[1]).write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n")
