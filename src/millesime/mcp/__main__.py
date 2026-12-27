"""`python -m millesime.mcp` over stdio, or `--transport streamable-http` on port 8100.

The HTTP form takes the port of the API: run one of the two, or give `--port`.
"""

import argparse

from millesime.api.settings import PORT
from millesime.config import Settings
from millesime.mcp.server import build_server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--port", type=int, default=PORT)
    arguments = parser.parse_args()
    server = build_server(Settings.load().database_url)
    if arguments.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host="127.0.0.1", port=arguments.port)


if __name__ == "__main__":
    main()
