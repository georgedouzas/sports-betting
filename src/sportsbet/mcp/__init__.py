"""Drive the library from an MCP server."""

from ._builders import build_bettor, build_dataloader
from ._server import run, server

__all__: list[str] = ['build_bettor', 'build_dataloader', 'run', 'server']
