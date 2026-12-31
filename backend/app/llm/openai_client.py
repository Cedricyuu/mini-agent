from collections.abc import Sequence
from json import JSONDecodeError
from typing import Any, cast

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    omit,
)
from openai.types.responses import FunctionToolParam, Response, ResponseInputParam

from app.agent.models import ModelResponse, TokenUsage, ToolSpec
from app.llm.base import ModelError

DEFAULT_MODEL = "gpt-5.4-mini"


def _token_count(value: object) -> int:
    # Usage is optional metadata. Incomplete counters must not discard an answer.
    return value if type(value) is int and value >= 0 else 0


class OpenAIAdapter:
    """One stateless Responses API request per call. The caller owns the client."""

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model: str = DEFAULT_MODEL,
        request_summary: bool = False,
        max_output_tokens: int = 4096,
    ) -> None:
        # The runtime controls the retry budget across all steps.
        self.client = client.with_options(max_retries=0)
        self.model = model
        self.request_summary = request_summary
        self.max_output_tokens = max_output_tokens

    async def generate(
        self,
        *,
        instructions: str,
        items: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        functions = [cast(FunctionToolParam, spec.function_schema()) for spec in tools]
        try:
            response = await self.client.responses.create(
                model=self.model,
                instructions=instructions,
                input=cast(ResponseInputParam, list(items)),
                tools=functions,
                parallel_tool_calls=False,
                max_output_tokens=self.max_output_tokens,
                store=False,
                reasoning={"summary": "auto"} if self.request_summary else omit,
            )
        except (JSONDecodeError, UnicodeDecodeError) as exc:
            raise ModelError("Malformed model response") from exc
        except APITimeoutError as exc:
            raise TimeoutError("Model request timed out") from exc
        except APIConnectionError as exc:
            raise ModelError("Model connection failed", retryable=True) from exc
        except APIStatusError as exc:
            status = exc.status_code
            raise ModelError(
                f"Model request failed (HTTP {status})",
                retryable=status in (408, 409, 429) or status >= 500,
            ) from exc
        except OpenAIError as exc:
            raise ModelError("Model request failed") from exc

        if not isinstance(response, Response) or not isinstance(response.output, list):
            raise ModelError("Malformed model response")
        usage = response.usage
        # The parser checks these fields. Serialization warnings can expose raw content.
        items_out = response.model_dump(
            mode="json", include={"output"}, exclude_none=True, warnings=False
        )
        return ModelResponse(
            status=response.status or "unknown",
            output=tuple(items_out["output"]),
            usage=TokenUsage(
                _token_count(getattr(usage, "input_tokens", None)),
                _token_count(getattr(usage, "output_tokens", None)),
            ),
        )
