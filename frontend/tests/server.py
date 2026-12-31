"""Serve the compiled UI against a disposable offline database for Playwright."""

import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import uvicorn


def main() -> None:
    frontend = Path(__file__).resolve().parents[1]
    if not (frontend / "dist" / "index.html").is_file():
        raise SystemExit("Build the frontend with npm run build before running npm test.")
    sys.path.insert(0, str(frontend.parent / "backend"))
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ["MINI_AGENT_TOKENIZER"] = "bytes"
    from app.llm.demo import DemoAdapter
    from app.main import create_app

    release = asyncio.Event()

    class PausableDemo(DemoAdapter):
        async def generate(self, *, instructions, items, tools):
            if items[-1].get("content") == "等待浏览器检查":
                await asyncio.wait_for(release.wait(), timeout=15)
            return await super().generate(instructions=instructions, items=items, tools=tools)

    temporary = TemporaryDirectory(prefix="mini-agent-e2e-")
    with temporary as directory, patch("app.llm.demo.DemoAdapter", PausableDemo):
        app = create_app(db_path=Path(directory) / "test.sqlite3")

        @app.post("/test/release")
        async def resume_model():
            release.set()

        @app.post("/test/cleanup")
        async def cleanup():
            temporary.cleanup()

        uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")


if __name__ == "__main__":
    main()
