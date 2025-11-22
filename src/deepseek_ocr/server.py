
import contextlib
import logging
import os
from collections.abc import AsyncIterator

import click
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount, Route
from starlette.responses import HTMLResponse
from starlette.types import Receive, Scope, Send
from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# DeepSeek OCR Helper
# ---------------------------------------------------------------------------

async def perform_ocr(image_url: str, api_base: str, api_key: str) -> str:
    """
    Call DeepSeek-OCR API (vLLM) to extract text from an image URL.
    """
    print(f"Connecting to DeepSeek-OCR at {api_base}...")
    
    client = AsyncOpenAI(api_key=api_key, base_url=api_base)
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Free OCR."}
            ]
        }
    ]
    
    try:
        response = await client.chat.completions.create(
            model="deepseek-ai/DeepSeek-OCR",
            messages=messages,
            max_tokens=2048,
            temperature=0.0,
            extra_body={
                "skip_special_tokens": False,
                "vllm_xargs": {
                    "ngram_size": 30,
                    "window_size": 90,
                    "whitelist_token_ids": [128821, 128822],
                },
            },
        )
        return response.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"OCR failed: {str(e)}")

# ---------------------------------------------------------------------------
# Main Server Logic
# ---------------------------------------------------------------------------

@click.command()
@click.option("--port", default=3001, help="Port to listen on for HTTP") # Default to 3001 to avoid conflict with weather
@click.option(
    "--api-base",
    default="http://localhost:8000/v1", 
    help="Base URL for the local vLLM instance",
)
@click.option(
    "--api-key",
    default="EMPTY",
    help="API Key for vLLM",
)
@click.option(
    "--log-level",
    default="INFO",
    help="Logging level",
)
def main(port: int, api_base: str, api_key: str, log_level: str) -> int:
    """Run a DeepSeek OCR MCP server using Streamable HTTP transport."""
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger("ocr-server")

    # Ignore specific closed resource errors (copied from reference)
    class IgnoreClosedResourceErrorFilter(logging.Filter):
        def filter(self, record):
            if "Error in message router" in record.getMessage():
                if record.exc_info:
                    exc_type = record.exc_info[0]
                    if exc_type and "ClosedResourceError" in exc_type.__name__:
                        return False
            return True

    logging.getLogger("mcp.server.streamable_http").addFilter(IgnoreClosedResourceErrorFilter())

    # Create MCP Server
    app = Server("deepseek-ocr-server")

    # Tool Implementation
    @app.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        ctx = app.request_context
        image_url = arguments.get("image_url")
        
        if not image_url:
            raise ValueError("'image_url' is required")

        # Truncate image_url for logging if it's a long data URI
        log_url = image_url
        if len(log_url) > 200:
            log_url = log_url[:100] + "...(truncated data URI)..." + log_url[-20:]

        await ctx.session.send_log_message(
            level="info",
            data=f"Processing OCR for image: {log_url}...", # Use truncated URL
            logger="ocr",
            related_request_id=ctx.request_id,
        )

        try:
            text = await perform_ocr(image_url, api_base, api_key)
        except Exception as err:
            await ctx.session.send_log_message(
                level="error",
                data=str(err),
                logger="ocr",
                related_request_id=ctx.request_id,
            )
            raise

        await ctx.session.send_log_message(
            level="info",
            data="OCR processing complete!",
            logger="ocr",
            related_request_id=ctx.request_id,
        )

        return [types.TextContent(type="text", text=text)]

    # Tool Registry
    @app.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="deepseek_ocr_extract",
                description="Extract text from an image URL using DeepSeek-OCR",
                inputSchema={
                    "type": "object",
                    "required": ["image_url"],
                    "properties": {
                        "image_url": {
                            "type": "string",
                            "description": "URL of the image to process (http/https or data URI)",
                        }
                    },
                },
            )
        ]

    # Session Manager
    session_manager = StreamableHTTPSessionManager(
        app=app,
        event_store=None,
        stateless=True,
    )

    async def handle_streamable_http(scope: Scope, receive: Receive, send: Send) -> None:
        await session_manager.handle_request(scope, receive, send)

    async def homepage(request):
        return HTMLResponse(
            """
            <html>
                <body>
                    <h1>DeepSeek OCR MCP Server</h1>
                    <p>Endpoint: <a href="/mcp">/mcp</a></p>
                </body>
            </html>
            """
        )

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with session_manager.run():
            logger.info(f"OCR MCP server running on port {port} 🚀")
            try:
                yield
            finally:
                logger.info("Shutting down...")

    starlette_app = Starlette(
        debug=False,
        routes=[
            Route("/", endpoint=homepage),
            Mount("/mcp", app=handle_streamable_http)
        ],
        lifespan=lifespan,
    )

    import uvicorn
    uvicorn.run(starlette_app, host="0.0.0.0", port=port)
    return 0

if __name__ == "__main__":
    main()
