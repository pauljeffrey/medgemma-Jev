from typing import Any

from openai import OpenAI
from openai.types.responses.image_detail import ImageDetail
from openai.types.shared import ReasoningEffort

from ..types import MessageList, SamplerBase, SamplerError, SamplerResponse

OPENAI_SYSTEM_MESSAGE_API = "You are a helpful assistant."


class ResponsesSampler(SamplerBase):
    """
    Sample from OpenAI's responses API
    """

    def __init__(
        self,
        model: str = "gpt-5.5",
        system_message: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 25_000,
        reasoning_effort: ReasoningEffort = "medium",
        max_retries: int = 5,
        client: OpenAI | None = None,
    ):
        uses_reasoning = reasoning_effort not in (None, "none")
        if uses_reasoning and temperature is not None:
            raise ValueError(
                "temperature is not supported when reasoning is enabled; "
                "set reasoning_effort=None or 'none' to use it"
            )
        self.client = client or OpenAI(max_retries=max_retries)
        self.model = model
        self.system_message = system_message
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature

    def _handle_image(
        self,
        image: str,
        encoding: str = "base64",
        format: str = "png",
        detail: ImageDetail = "auto",
    ) -> dict[str, Any]:
        return {
            "type": "input_image",
            "image_url": f"data:image/{format};{encoding},{image}",
            "detail": detail,
        }

    def _handle_text(self, text: str) -> dict[str, Any]:
        return {"type": "input_text", "text": text}

    def _pack_message(self, role: str, content: Any) -> dict[str, Any]:
        return {"role": role, "content": content}

    def _request_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        return kwargs

    def __call__(self, message_list: MessageList) -> SamplerResponse:
        if self.system_message:
            message_list = [
                self._pack_message("developer", self.system_message)
            ] + message_list

        response = self.client.responses.create(
            input=message_list,  # type: ignore[arg-type]
            **self._request_kwargs(),
        )

        if response.status != "completed":
            reason = (
                response.incomplete_details.reason
                if response.incomplete_details
                else None
            )
            raise SamplerError(
                f"Response {response.id} has status={response.status!r} "
                f"(reason={reason!r}, error={response.error!r})"
            )
        if not response.output_text:
            raise SamplerError(f"Response {response.id} contains no output text")

        return SamplerResponse(
            response_text=response.output_text,
            response_metadata={
                "usage": response.usage,
                "response_id": response.id,
                "model": response.model,
            },
            actual_queried_message_list=message_list,
        )
