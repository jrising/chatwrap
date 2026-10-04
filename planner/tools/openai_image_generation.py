"""
OpenAI Responses API image-generation tool.

This tool invokes OpenAI's `image_generation` Responses API tool and returns
generated images as normalized Artifacts rather than display text.

Usage:
    invocation = ToolInvocation(
        operation_id="op_123",
        conversation_id="conv_123",
        arguments={
            "prompt": "A clean schematic of a carbon-cycle box model",
            "size": "1024x1536",
            "quality": "high",
            "output_format": "webp",
        },
        config={},
        context=None,
        provenance_requirements={},
    )
    result = openai_image_generation(invocation)

Arguments:
    prompt: Required textual generation/edit instruction.
    images: Optional list of image URLs or data URLs for edits.
    previous_response_id: Optional prior Responses ID for multi-turn edits.
    model, size, quality, output_format, output_compression, background,
    action: Optional per-call overrides for configured defaults.

Configuration:
    response_model: Mainline model which invokes image generation.
    image_model: GPT Image model.
    timeout_seconds: OpenAI client timeout.
    allow_remote_image_urls: Whether HTTPS image URLs are permitted.

The image bytes are stored in Artifacts. Raw output intentionally excludes the
base64 image payload, preventing oversized logs and accidental re-injection.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping
from typing import Any

from openai import OpenAI

# Replace with the actual locations in your project.
from ..contracts import Artifact, ToolInvocation, ToolResult


_IMAGE_MODELS = {
    "gpt-image-2.5-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2",
    "gpt-image-1.5",
    "gpt-image-1",
    "gpt-image-1-mini",
}
_QUALITIES = {"low", "medium", "high", "auto", "xhigh", "max"}
_FORMATS = {"png", "jpeg", "webp"}
_BACKGROUNDS = {"transparent", "opaque", "auto"}
_ACTIONS = {"auto", "generate", "edit"}


def openai_image_generation(invocation: ToolInvocation) -> ToolResult:
    """Generate or edit images through OpenAI's Responses API."""
    try:
        args = dict(invocation.arguments)
        config = dict(invocation.config)

        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _failure("invalid_arguments", "`prompt` must be a non-empty string.")

        response_model = _str_option(
            args, config, "response_model", default="gpt-6-astra"
        )
        image_model = _str_option(
            args, config, "image_model", default="gpt-image-2.5-flare"
        )
        if image_model not in _IMAGE_MODELS:
            return _failure("invalid_image_model", f"Unsupported image model: {image_model}")

        size = _str_option(args, config, "size", default="auto")
        quality = _str_option(args, config, "quality", default="auto")
        output_format = _str_option(args, config, "output_format", default="png")
        background = _str_option(args, config, "background", default="auto")
        action = _str_option(args, config, "action", default="auto")

        if quality not in _QUALITIES:
            return _failure("invalid_quality", f"Unsupported quality: {quality}")
        if output_format not in _FORMATS:
            return _failure("invalid_output_format", f"Unsupported format: {output_format}")
        if background not in _BACKGROUNDS:
            return _failure("invalid_background", f"Unsupported background: {background}")
        if action not in _ACTIONS:
            return _failure("invalid_action", f"Unsupported action: {action}")
        if background == "transparent" and output_format == "jpeg":
            return _failure(
                "invalid_background",
                "Transparent backgrounds require PNG or WebP output.",
            )

        compression = args.get(
            "output_compression",
            config.get("output_compression"),
        )
        if compression is not None:
            if output_format not in {"jpeg", "webp"}:
                return _failure(
                    "invalid_output_compression",
                    "output_compression is valid only for JPEG and WebP.",
                )
            if isinstance(compression, bool) or not isinstance(compression, int):
                return _failure(
                    "invalid_output_compression",
                    "output_compression must be an integer from 0 through 100.",
                )
            if not 0 <= compression <= 100:
                return _failure(
                    "invalid_output_compression",
                    "output_compression must be in [0, 100].",
                )

        input_content: list[dict[str, Any]] = [
            {"type": "input_text", "text": prompt.strip()}
        ]
        images = args.get("images", [])
        if images is None:
            images = []
        if not isinstance(images, list):
            return _failure("invalid_images", "`images` must be a list.")

        allow_remote_urls = bool(config.get("allow_remote_image_urls", False))
        for image in images:
            image_url = _image_url(image, allow_remote_urls=allow_remote_urls)
            if image_url is None:
                return _failure(
                    "invalid_image",
                    "Each image must be a data URL, or an HTTPS URL when enabled.",
                )
            input_content.append({"type": "input_image", "image_url": image_url})

        previous_response_id = args.get("previous_response_id")
        if previous_response_id is not None and not isinstance(previous_response_id, str):
            return _failure(
                "invalid_previous_response_id",
                "`previous_response_id` must be a string.",
            )

        tool_definition: dict[str, Any] = {
            "type": "image_generation",
            "model": image_model,
            "size": size,
            "quality": quality,
            "output_format": output_format,
            "background": background,
            "action": action,
        }
        if compression is not None:
            tool_definition["output_compression"] = compression

        timeout = config.get("timeout_seconds", 120)
        client = OpenAI(
            api_key=config.get("api_key") or os.environ.get("OPENAI_API_KEY"),
            timeout=timeout,
        )

        request: dict[str, Any] = {
            "model": response_model,
            "input": [{"role": "user", "content": input_content}],
            "tools": [tool_definition],
            "tool_choice": {"type": "image_generation"},
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id

        response = client.responses.create(**request)

        artifacts: list[Artifact] = []
        image_metadata: list[dict[str, Any]] = []

        for item in response.output:
            if getattr(item, "type", None) != "image_generation_call":
                continue

            encoded_image = getattr(item, "result", None)
            if not isinstance(encoded_image, str) or not encoded_image:
                continue

            try:
                image_bytes = base64.b64decode(encoded_image, validate=True)
            except (ValueError, TypeError) as exc:
                return _failure(
                    "invalid_image_response",
                    f"OpenAI returned invalid base64 image data: {exc}",
                )

            call_id = getattr(item, "id", None)
            revised_prompt = getattr(item, "revised_prompt", None)
            extension = "jpg" if output_format == "jpeg" else output_format
            mime_type = f"image/{output_format}"

            artifact = Artifact(
                # Replace these field names if your concrete Artifact differs.
                artifact_id=f"{invocation.operation_id or 'image'}-{len(artifacts) + 1}",
                type="image",
                data=image_bytes,
                mime_type=mime_type,
                filename=f"generated-image-{len(artifacts) + 1}.{extension}",
                metadata={
                    "source": "openai.image_generation",
                    "response_id": response.id,
                    "image_generation_call_id": call_id,
                    "revised_prompt": revised_prompt,
                    "image_model": image_model,
                    "output_format": output_format,
                    "size": size,
                    "quality": quality,
                    "background": background,
                },
            )
            artifacts.append(artifact)
            image_metadata.append(
                {
                    "artifact_id": artifact.artifact_id,
                    "image_generation_call_id": call_id,
                    "revised_prompt": revised_prompt,
                    "mime_type": mime_type,
                }
            )

        if not artifacts:
            return _failure(
                "no_image_generated",
                "The OpenAI response contained no image_generation_call result.",
                raw_output={
                    "response_id": response.id,
                    "output_types": [
                        getattr(item, "type", "unknown") for item in response.output
                    ],
                },
            )

        return ToolResult(
            success=True,
            artifacts=artifacts,
            raw_output={
                "response_id": response.id,
                "model": response.model,
                "images": image_metadata,
            },
            metadata={
                "provider": "openai",
                "tool": "image_generation",
                "operation_id": invocation.operation_id,
            },
        )

    except Exception as exc:
        # Do not expose provider exceptions or request material to end users.
        return _failure(
            "image_generation_failed",
            "OpenAI image generation failed.",
            raw_output={"exception_type": type(exc).__name__},
        )


def _str_option(
    arguments: Mapping[str, Any],
    config: Mapping[str, Any],
    name: str,
    *,
    default: str,
) -> str:
    """Get a string option, with invocation arguments overriding configuration."""
    value = arguments.get(name, config.get(name, default))
    if not isinstance(value, str):
        raise ValueError(f"`{name}` must be a string.")
    return value


def _image_url(value: Any, *, allow_remote_urls: bool) -> str | None:
    """Validate accepted edit-image references without fetching their contents."""
    if isinstance(value, Mapping):
        value = value.get("image_url")

    if not isinstance(value, str):
        return None

    if value.startswith("data:image/"):
        return value

    if allow_remote_urls and value.startswith("https://"):
        return value

    return None


def _failure(
    code: str,
    message: str,
    *,
    raw_output: Mapping[str, Any] | None = None,
) -> ToolResult:
    """Return a normalized, non-throwing tool failure."""
    return ToolResult(
        success=False,
        artifacts=[],
        error={"code": code, "message": message},
        raw_output=dict(raw_output) if raw_output is not None else None,
        metadata={
            "provider": "openai",
            "tool": "image_generation",
        },
    )
