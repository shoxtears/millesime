"""`python -m millesime.mcp`, over stdio. Over streamable HTTP the API serves it at `/mcp`."""

from millesime.config import Settings
from millesime.mcp.server import build_server


def main() -> None:
    settings = Settings.load()
    build_server(settings.database_url, settings.today).run("stdio")


if __name__ == "__main__":
    main()
