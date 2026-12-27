"""`python -m millesime.mcp`, over stdio. Over streamable HTTP the API serves it at `/mcp`."""

from millesime.config import Settings
from millesime.mcp.server import build_server


def main() -> None:
    build_server(Settings.load().database_url).run("stdio")


if __name__ == "__main__":
    main()
