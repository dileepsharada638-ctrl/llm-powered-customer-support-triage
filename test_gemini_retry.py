"""Tests for transient Gemini API retries and final error diagnostics."""

import json
import logging
import os
import unittest
from unittest.mock import MagicMock, call, patch

from google.genai import errors as genai_errors

import classifier
import sample_ticket_generator
from classifier import GeminiRequestError
from gemini_retry import retry_gemini_request


def _api_error(status_code, message="Temporary Gemini failure."):
    error_type = (
        genai_errors.ServerError
        if status_code >= 500
        else genai_errors.ClientError
    )
    return error_type(
        status_code,
        {"error": {"message": message, "status": "UNAVAILABLE"}},
    )


class GeminiRetryTests(unittest.TestCase):
    def test_retries_server_errors_with_exponential_delays(self):
        request = MagicMock(
            side_effect=[_api_error(503), _api_error(500), "success"]
        )

        with patch("gemini_retry.time.sleep") as sleep:
            result = retry_gemini_request(
                request,
                logger=logging.getLogger("test.gemini_retry"),
                operation="test request",
            )

        self.assertEqual(result, "success")
        self.assertEqual(request.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])

    def test_stops_after_three_retries_and_raises_final_server_error(self):
        final_error = _api_error(503)
        request = MagicMock(side_effect=final_error)

        with patch("gemini_retry.time.sleep") as sleep:
            with self.assertRaises(genai_errors.ServerError) as raised:
                retry_gemini_request(
                    request,
                    logger=logging.getLogger("test.gemini_retry"),
                    operation="test request",
                )

        self.assertIs(raised.exception, final_error)
        self.assertEqual(request.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(2), call(4), call(8)])

    def test_does_not_retry_permanent_client_errors(self):
        for status_code in (400, 401, 403):
            with self.subTest(status_code=status_code):
                request = MagicMock(side_effect=_api_error(status_code))
                with patch("gemini_retry.time.sleep") as sleep:
                    with self.assertRaises(genai_errors.ClientError):
                        retry_gemini_request(
                            request,
                            logger=logging.getLogger("test.gemini_retry"),
                            operation="test request",
                        )

                request.assert_called_once()
                sleep.assert_not_called()

    def test_classifier_logs_final_error_without_exposing_api_key(self):
        api_key = "private-test-api-key"
        final_error = _api_error(503, f"Temporary failure for {api_key}.")
        client = MagicMock()
        client.__enter__.return_value = client
        client.models.generate_content.side_effect = final_error

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": api_key, "GEMINI_MODEL": "test-model"},
        ):
            with patch("classifier.genai.Client", return_value=client) as client_factory:
                with patch("gemini_retry.time.sleep") as sleep:
                    with self.assertLogs("classifier", level="ERROR") as logs:
                        with self.assertRaises(GeminiRequestError):
                            classifier.classify_ticket("Synthetic test complaint.")

        self.assertEqual(client.models.generate_content.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(2), call(4), call(8)])
        self.assertEqual(
            client_factory.call_args.kwargs["http_options"].retry_options.attempts,
            1,
        )
        log_output = "\n".join(logs.output)
        self.assertIn("HTTP 503", log_output)
        self.assertIn("Temporary failure", log_output)
        self.assertNotIn(api_key, log_output)

    def test_sample_generation_uses_the_same_retry_policy(self):
        categories_and_teams = (
            ("Billing", "Billing Team"),
            ("Refund", "Returns Team"),
            ("Shipping", "Shipping Team"),
            ("Account", "Account Support"),
            ("Technical Issue", "Technical Support"),
            ("Product Issue", "Product Support"),
            ("General Inquiry", "Customer Support"),
        )
        priorities = ("P1", "P2", "P3")
        sentiments = ("Positive", "Negative", "Neutral")
        sample_tickets = [
            {
                "ticket_text": f"Synthetic test complaint {index}.",
                "category": categories_and_teams[index % len(categories_and_teams)][0],
                "priority": priorities[index % len(priorities)],
                "sentiment": sentiments[index % len(sentiments)],
                "team": categories_and_teams[index % len(categories_and_teams)][1],
                "reply": "We can help review this issue.",
            }
            for index in range(20)
        ]
        client = MagicMock()
        client.__enter__.return_value = client
        client.models.generate_content.side_effect = [
            _api_error(503),
            MagicMock(text=json.dumps(sample_tickets)),
        ]

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "private-test-api-key", "GEMINI_MODEL": "test-model"},
        ):
            with patch(
                "sample_ticket_generator.genai.Client",
                return_value=client,
            ) as client_factory:
                with patch("gemini_retry.time.sleep") as sleep:
                    generated = sample_ticket_generator.generate_sample_tickets(20)

        self.assertEqual(len(generated), 20)
        self.assertEqual(client.models.generate_content.call_count, 2)
        self.assertEqual(sleep.call_args_list, [call(2)])
        self.assertEqual(
            client_factory.call_args.kwargs["http_options"].retry_options.attempts,
            1,
        )


if __name__ == "__main__":
    unittest.main()
