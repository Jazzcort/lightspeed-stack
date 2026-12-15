"""Tests for application exception handler registration and serialization."""

import json

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from agui.errors import AGUIError, RunIdConflictError
from app.exceptions.handlers import register_application_exception_handlers
from app.exceptions.mappings import (
    agui_exception_handler,
    conversation_exception_handler,
    prompt_exception_handler,
)
from conversations.display_history.errors import (
    ConversationHistoryError,
    ConversationNotFoundError,
)
from models.api.responses.error import (
    ConflictResponse,
    InternalServerErrorResponse,
    NotFoundResponse,
)
from models.api.responses.error.bases import AbstractErrorResponse
from prompts.exceptions import PromptError, PromptNotFoundError
from tests.unit.app.exceptions.helpers import (
    CONVERSATION_ID,
    PROMPT_ID,
    RESPONSE_ID,
    UnmappedAGUIError,
    UnmappedConversationHistoryError,
    UnmappedPromptError,
    http_request,
)


def _assert_matches_http_exception(
    response: JSONResponse, error: AbstractErrorResponse
) -> None:
    """JSON body matches FastAPI HTTPException(**error.model_dump())."""
    http_exc = HTTPException(**error.model_dump())
    assert response.status_code == http_exc.status_code
    assert json.loads(bytes(response.body)) == {"detail": http_exc.detail}


def test_register_application_exception_handlers() -> None:
    """Domain errors are handled through each module's base class."""
    app = FastAPI()
    register_application_exception_handlers(app)
    assert (
        app.exception_handlers[ConversationHistoryError]
        is conversation_exception_handler
    )
    assert app.exception_handlers[PromptError] is prompt_exception_handler
    assert app.exception_handlers[AGUIError] is agui_exception_handler


@pytest.mark.parametrize(
    ("handler", "exc", "expected"),
    [
        (
            conversation_exception_handler,
            ConversationNotFoundError(CONVERSATION_ID),
            NotFoundResponse(resource="conversation", resource_id=CONVERSATION_ID),
        ),
        (
            agui_exception_handler,
            RunIdConflictError(RESPONSE_ID),
            ConflictResponse.run_id(RESPONSE_ID),
        ),
        (
            prompt_exception_handler,
            PromptNotFoundError(PROMPT_ID),
            NotFoundResponse(resource="prompt", resource_id=PROMPT_ID),
        ),
    ],
    ids=["conversation", "agui", "prompt"],
)
def test_handler_serializes_mapped_error_like_http_exception(
    handler, exc, expected
) -> None:
    """Each domain handler is wired to its mapping table and serializes like HTTPException."""
    _assert_matches_http_exception(handler(http_request("POST"), exc), expected)


@pytest.mark.parametrize(
    ("handler", "exc"),
    [
        (
            conversation_exception_handler,
            UnmappedConversationHistoryError(),
        ),
        (
            agui_exception_handler,
            UnmappedAGUIError(),
        ),
        (
            prompt_exception_handler,
            UnmappedPromptError(),
        ),
    ],
    ids=["conversation", "agui", "prompt"],
)
def test_unmapped_error_is_sanitized(handler, exc) -> None:
    """Unmapped domain errors return a generic 500 without internal details."""
    response = handler(
        http_request("POST"),
        exc,
    )
    assert b"secret-internal-detail" not in response.body
    _assert_matches_http_exception(response, InternalServerErrorResponse.generic())
