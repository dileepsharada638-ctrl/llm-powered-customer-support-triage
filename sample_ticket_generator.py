"""Generate validated synthetic support tickets with the configured Gemini model."""

import json
import logging
import os
import re

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from gemini_retry import retry_gemini_request


logger = logging.getLogger(__name__)

_TEAM_BY_CATEGORY = {
    "Billing": "Billing Team",
    "Refund": "Returns Team",
    "Shipping": "Shipping Team",
    "Account": "Account Support",
    "Technical Issue": "Technical Support",
    "Product Issue": "Product Support",
    "General Inquiry": "Customer Support",
}
_ALLOWED_COUNTS = (20, 30, 40)
_PRIORITIES = ("P1", "P2", "P3")
_SENTIMENTS = ("Positive", "Negative", "Neutral")
_REQUIRED_FIELDS = {
    "ticket_text",
    "category",
    "priority",
    "sentiment",
    "team",
    "reply",
}
_RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "ticket_text": {"type": "STRING"},
            "category": {"type": "STRING", "enum": list(_TEAM_BY_CATEGORY)},
            "priority": {"type": "STRING", "enum": list(_PRIORITIES)},
            "sentiment": {"type": "STRING", "enum": list(_SENTIMENTS)},
            "team": {"type": "STRING", "enum": list(_TEAM_BY_CATEGORY.values())},
            "reply": {"type": "STRING"},
        },
        "required": [
            "ticket_text",
            "category",
            "priority",
            "sentiment",
            "team",
            "reply",
        ],
        "propertyOrdering": [
            "ticket_text",
            "category",
            "priority",
            "sentiment",
            "team",
            "reply",
        ],
    },
}
_SYSTEM_INSTRUCTION = """
Create fictional, synthetic customer support ticket examples for software testing.
Never use or imitate real customer information. Do not include names, email
addresses, phone numbers, street addresses, account numbers, or order numbers.
Use first-person complaint text without identifying details.

Use each of these categories at least twice: Billing, Refund, Shipping, Account,
Technical Issue, Product Issue, General Inquiry. Include every priority (P1, P2,
P3) and sentiment (Positive, Negative, Neutral), distributing the remaining
tickets across the categories and values for variety.

Assign exactly these teams:
Billing=Billing Team, Refund=Returns Team, Shipping=Shipping Team,
Account=Account Support, Technical Issue=Technical Support,
Product Issue=Product Support, General Inquiry=Customer Support.
Use P1 only for critical security, fraud, or broad service outages; P2 for
serious blocked tasks or significant failures; otherwise use P3. Sentiment must
match the complaint's tone. Write a concise, empathetic, context-aware reply.
Do not claim an action has already been taken or promise an outcome. Return only
the requested structured JSON array.
"""
_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?\d[\s().-]*){10,15}(?!\d)")


class SampleTicketGenerationError(Exception):
    """Base error for synthetic sample ticket generation."""


class InvalidSampleTicketResponseError(SampleTicketGenerationError):
    """Raised when Gemini's response does not satisfy the required ticket schema."""


def _redact_api_key(message, api_key):
    """Remove API keys from diagnostics before they are written to logs."""
    safe_message = str(message)
    if api_key:
        safe_message = safe_message.replace(api_key, "[REDACTED]")
    return _API_KEY_PATTERN.sub("[REDACTED]", safe_message)[:1000]


def _validate_tickets(response_text, ticket_count):
    """Validate the complete generated batch before allowing any database writes."""
    try:
        tickets = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise InvalidSampleTicketResponseError(
            "Gemini returned invalid sample ticket data. Please try again."
        ) from error

    if not isinstance(tickets, list) or len(tickets) != ticket_count:
        raise InvalidSampleTicketResponseError(
            "Gemini did not return the requested number of sample tickets."
        )

    seen_complaints = set()
    categories = set()
    priorities = set()
    sentiments = set()

    for ticket in tickets:
        if not isinstance(ticket, dict) or set(ticket) != _REQUIRED_FIELDS:
            raise InvalidSampleTicketResponseError(
                "Gemini returned a ticket with missing or unexpected fields."
            )

        for field in _REQUIRED_FIELDS:
            value = ticket[field]
            if not isinstance(value, str) or not value.strip():
                raise InvalidSampleTicketResponseError(
                    "Gemini returned an empty or invalid ticket field."
                )
            ticket[field] = value.strip()

        if len(ticket["ticket_text"]) > 4000 or len(ticket["reply"]) > 2000:
            raise InvalidSampleTicketResponseError(
                "Gemini returned sample ticket text that is too long."
            )
        if ticket["category"] not in _TEAM_BY_CATEGORY:
            raise InvalidSampleTicketResponseError(
                "Gemini returned an unsupported ticket category."
            )
        if ticket["priority"] not in _PRIORITIES:
            raise InvalidSampleTicketResponseError(
                "Gemini returned an unsupported ticket priority."
            )
        if ticket["sentiment"] not in _SENTIMENTS:
            raise InvalidSampleTicketResponseError(
                "Gemini returned an unsupported ticket sentiment."
            )
        if ticket["team"] != _TEAM_BY_CATEGORY[ticket["category"]]:
            raise InvalidSampleTicketResponseError(
                "Gemini assigned a support team that does not match the category."
            )
        generated_text = f'{ticket["ticket_text"]}\n{ticket["reply"]}'
        if _EMAIL_PATTERN.search(generated_text) or _PHONE_PATTERN.search(
            generated_text
        ):
            raise InvalidSampleTicketResponseError(
                "Gemini returned sample text containing contact information."
            )

        normalized_complaint = " ".join(ticket["ticket_text"].casefold().split())
        if normalized_complaint in seen_complaints:
            raise InvalidSampleTicketResponseError(
                "Gemini returned duplicate sample complaints."
            )
        seen_complaints.add(normalized_complaint)
        categories.add(ticket["category"])
        priorities.add(ticket["priority"])
        sentiments.add(ticket["sentiment"])

    if categories != set(_TEAM_BY_CATEGORY):
        raise InvalidSampleTicketResponseError(
            "Gemini did not include every required ticket category."
        )
    if priorities != set(_PRIORITIES) or sentiments != set(_SENTIMENTS):
        raise InvalidSampleTicketResponseError(
            "Gemini did not include every required priority and sentiment."
        )

    return tickets


def generate_sample_tickets(ticket_count):
    """Generate and return a validated batch using GEMINI_API_KEY and GEMINI_MODEL."""
    if type(ticket_count) is not int or ticket_count not in _ALLOWED_COUNTS:
        raise SampleTicketGenerationError(
            "Choose 20, 30, or 40 sample tickets to generate."
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not api_key or not model:
        raise SampleTicketGenerationError(
            "Gemini is not configured. Check GEMINI_API_KEY and GEMINI_MODEL."
        )

    try:
        with genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=90000,
                # Disable SDK retries so the shared helper controls their timing.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ) as client:
            response = retry_gemini_request(
                lambda: client.models.generate_content(
                    model=model,
                    contents=(
                        f"Generate exactly {ticket_count} distinct synthetic support "
                        "tickets. Each ticket must include the complaint, its "
                        "category, priority, sentiment, assigned team, and suggested "
                        "reply."
                    ),
                    config=types.GenerateContentConfig(
                        system_instruction=_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=_RESPONSE_SCHEMA,
                        temperature=0.7,
                        max_output_tokens=8192,
                    ),
                ),
                logger=logger,
                operation="sample ticket generation",
            )
    except genai_errors.APIError as error:
        status_code = getattr(error, "code", None) or "unknown"
        status = getattr(error, "status", None) or "unknown"
        detail = getattr(error, "message", None) or "No API error message provided."
        logger.error(
            "Gemini sample ticket request failed after retry handling "
            "(HTTP %s, status %s): %s",
            status_code,
            status,
            _redact_api_key(detail, api_key),
        )
        raise SampleTicketGenerationError(
            "Gemini could not generate sample tickets. Check server logs and try again."
        ) from error
    except (httpx.HTTPError, TimeoutError) as error:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None) or "unavailable"
        logger.error(
            "Gemini sample ticket network request failed (HTTP status %s): %s",
            status_code,
            _redact_api_key(error, api_key),
        )
        raise SampleTicketGenerationError(
            "Gemini could not be reached. Check the network and try again."
        ) from error

    response_text = getattr(response, "text", None)
    if not isinstance(response_text, str) or not response_text.strip():
        raise InvalidSampleTicketResponseError(
            "Gemini returned no sample ticket data. Please try again."
        )

    return _validate_tickets(response_text, ticket_count)
