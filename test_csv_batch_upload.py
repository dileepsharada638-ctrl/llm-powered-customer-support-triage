"""Focused tests for CSV imports and existing ticket routes."""

import io
import json
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import database
import main
from google.genai import errors as genai_errors
from classifier import GeminiRequestError


_CLASSIFICATION = {
    "category": "Billing",
    "priority": "P2",
    "sentiment": "Negative",
    "team": "Billing Team",
    "reply": "Thanks for reporting this. We can review the billing details.",
}


class CsvBatchUploadTests(unittest.TestCase):
    def setUp(self):
        self.original_database_path = database.DATABASE_PATH
        self.original_testing = main.app.config["TESTING"]
        self.temp_directory = tempfile.TemporaryDirectory()
        database.DATABASE_PATH = Path(self.temp_directory.name) / "test_tickets.db"
        database.initialize_db()
        main.app.config["TESTING"] = True
        self.client = main.app.test_client()

    def tearDown(self):
        main.app.config["TESTING"] = self.original_testing
        database.DATABASE_PATH = self.original_database_path
        self.temp_directory.cleanup()

    def _upload(self, content, filename="tickets.csv"):
        return self.client.post(
            "/upload-csv",
            data={"csv_file": (io.BytesIO(content.encode("utf-8")), filename)},
            content_type="multipart/form-data",
        )

    def _saved_ticket_count(self):
        return len(database.get_all_tickets())

    def _insert_incomplete_csv_ticket(self, source_id, subject, body):
        connection = sqlite3.connect(database.DATABASE_PATH)
        try:
            cursor = connection.execute(
                "INSERT INTO tickets (ticket_text, status) VALUES (?, ?)",
                (
                    database.format_csv_ticket_text(source_id, subject, body),
                    "In Progress",
                ),
            )
            connection.commit()
            return cursor.lastrowid
        finally:
            connection.close()

    def _assert_count(self, response, counter_name, expected):
        pattern = (
            rb'class="batch-count-card count-' + counter_name.encode("ascii")
            + rb'">\s*<span>[^<]+</span>\s*<strong>(\d+)</strong>'
        )
        match = re.search(pattern, response.data)
        self.assertIsNotNone(match)
        self.assertEqual(int(match.group(1)), expected)

    def test_uploads_three_valid_rows_and_updates_dashboard(self):
        csv_content = (
            "id,subject,body\n"
            "101,Payment Issue,I was charged twice for my subscription.\n"
            "102,Login Issue,I cannot access my account.\n"
            "103,Delivery Issue,My order has not arrived.\n"
        )
        with patch("main.classify_ticket", return_value=_CLASSIFICATION) as classifier:
            response = self._upload(csv_content)

        self.assertEqual(response.status_code, 200)
        self._assert_count(response, "processed", 3)
        self._assert_count(response, "failed", 0)
        self._assert_count(response, "skipped", 0)
        self.assertIn(b"Payment Issue", response.data)
        self.assertIn(b"Billing", response.data)
        self.assertIn(b"Billing Team", response.data)
        self.assertIn(b"Thanks for reporting this.", response.data)
        self.assertEqual(classifier.call_count, 3)
        self.assertEqual(self._saved_ticket_count(), 3)
        self.assertIn(b"101", response.data)

        dashboard = self.client.get("/")
        ticket_list = self.client.get("/tickets")
        ticket_id = next(
            row[0]
            for row in database.get_all_tickets()
            if "Payment Issue" in database.display_ticket_text(row[1])
        )
        ticket_detail = self.client.get(f"/ticket/{ticket_id}")
        self.assertIn(b'class="stat-value">3</div>', dashboard.data)
        self.assertIn(b"CSV Batch Upload", dashboard.data)
        self.assertIn(b"Browse Files", dashboard.data)
        self.assertIn(b'accept=".csv,text/csv"', dashboard.data)
        self.assertIn(b"Upload and Process", dashboard.data)
        self.assertIn(b"Classify and submit", dashboard.data)
        self.assertIn(b"Payment Issue", ticket_list.data)
        self.assertNotIn(b"CSV_SOURCE_ID", ticket_list.data)
        self.assertEqual(ticket_detail.status_code, 200)
        self.assertIn(b"Payment Issue", ticket_detail.data)
        self.assertNotIn(b"CSV_SOURCE_ID", ticket_detail.data)

    def test_uploads_multiple_rows_and_skips_duplicate_ids(self):
        rows = ["id,subject,body"]
        rows.extend(f"{index},Issue {index},Complaint {index}" for index in range(1, 13))
        rows.append("1,Duplicate,This source ID is already in this file")
        csv_content = "\n".join(rows) + "\n"

        with patch("main.classify_ticket", return_value=_CLASSIFICATION) as classifier:
            response = self._upload(csv_content)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(classifier.call_count, 12)
            self.assertEqual(self._saved_ticket_count(), 12)

            repeated_response = self._upload(
                "id,subject,body\n1,Repeated import,This ID already exists\n"
            )

        self._assert_count(response, "processed", 12)
        self._assert_count(response, "failed", 0)
        self._assert_count(response, "skipped", 1)
        self.assertIn(
            b"This CSV ID has already been classified and saved.",
            repeated_response.data,
        )
        self.assertEqual(classifier.call_count, 12)
        self.assertEqual(self._saved_ticket_count(), 12)

    def test_missing_columns_empty_files_and_wrong_extensions_are_rejected(self):
        invalid_uploads = (
            ("id,subject\n1,Missing body\n", "tickets.csv"),
            ("", "empty.csv"),
            ("id,subject,body\n", "tickets.txt"),
            ("id,subject,body\n", "header-only.csv"),
            ('id,subject,body\n"1,Unclosed quote,Complaint', "malformed.csv"),
        )
        with patch("main.classify_ticket") as classifier:
            missing_file = self.client.post(
                "/upload-csv",
                data={},
                content_type="multipart/form-data",
            )
            self.assertEqual(missing_file.status_code, 302)
            self.assertIn(
                b'class="flash flash-error"',
                self.client.get(missing_file.headers["Location"]).data,
            )

            for content, filename in invalid_uploads:
                response = self._upload(content, filename)
                self.assertEqual(response.status_code, 302)
                dashboard = self.client.get(response.headers["Location"])
                self.assertIn(b'class="flash flash-error"', dashboard.data)

        classifier.assert_not_called()
        self.assertEqual(self._saved_ticket_count(), 0)

    def test_empty_missing_and_malformed_rows_are_counted(self):
        csv_content = (
            "id,subject,body\n"
            "\n"
            ",, \n"
            "101,Missing Body,\n"
            "102,Malformed,Has,extra,column\n"
            "103,Valid,Complaint text\n"
        )
        with patch("main.classify_ticket", return_value=_CLASSIFICATION):
            response = self._upload(csv_content)

        self.assertEqual(response.status_code, 200)
        self._assert_count(response, "processed", 1)
        self._assert_count(response, "failed", 1)
        self._assert_count(response, "skipped", 3)
        self.assertIn(b"Empty row.", response.data)
        self.assertIn(b"different number of values", response.data)
        self.assertEqual(self._saved_ticket_count(), 1)

    def test_gemini_failure_does_not_discard_successful_rows(self):
        csv_content = (
            "id,subject,body\n"
            "201,First,This row should succeed.\n"
            "202,Second,This row should fail classification.\n"
            "203,Third,This row should also succeed.\n"
        )

        def classify(complaint):
            if "Second" in complaint:
                raise GeminiRequestError("Gemini classification failed.")
            return _CLASSIFICATION

        with patch("main.classify_ticket", side_effect=classify):
            response = self._upload(csv_content)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Gemini classification failed.", response.data)
        self.assertEqual(self._saved_ticket_count(), 2)

    def test_csv_ticket_is_saved_once_after_a_gemini_retry(self):
        csv_content = "id,subject,body\n301,One retry,This is a synthetic complaint.\n"
        client = MagicMock()
        client.__enter__.return_value = client
        client.models.generate_content.side_effect = [
            genai_errors.ServerError(
                503,
                {"error": {"message": "Temporary service issue."}},
            ),
            MagicMock(text=json.dumps(_CLASSIFICATION)),
        ]

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "private-test-api-key", "GEMINI_MODEL": "test-model"},
        ):
            with patch("classifier.genai.Client", return_value=client):
                with patch("gemini_retry.time.sleep") as sleep:
                    response = self._upload(csv_content)
                    repeat_response = self._upload(csv_content)

        self.assertEqual(response.status_code, 200)
        self._assert_count(response, "processed", 1)
        self.assertIn(
            b"This CSV ID has already been classified and saved.",
            repeat_response.data,
        )
        self.assertEqual(client.models.generate_content.call_count, 2)
        self.assertEqual(sleep.call_args_list, [call(2)])
        self.assertEqual(self._saved_ticket_count(), 1)

    def test_failed_classification_can_be_retried_on_a_later_upload(self):
        csv_content = "id,subject,body\n302,Retry later,This complaint failed before.\n"
        with patch(
            "main.classify_ticket",
            side_effect=GeminiRequestError("Temporary classification failure."),
        ):
            first_response = self._upload(csv_content)

        self._assert_count(first_response, "failed", 1)
        self.assertEqual(self._saved_ticket_count(), 0)

        with patch("main.classify_ticket", return_value=_CLASSIFICATION) as classifier:
            retry_response = self._upload(csv_content)

        self._assert_count(retry_response, "processed", 1)
        self.assertEqual(classifier.call_count, 1)
        self.assertEqual(self._saved_ticket_count(), 1)

    def test_retry_updates_existing_incomplete_ticket_in_place(self):
        source_id = "303"
        ticket_id = self._insert_incomplete_csv_ticket(
            source_id,
            "Old subject",
            "The original incomplete complaint.",
        )
        csv_content = (
            "id,subject,body\n"
            "303,Retried subject,The complaint was reprocessed successfully.\n"
        )

        with patch("main.classify_ticket", return_value=_CLASSIFICATION) as classifier:
            response = self._upload(csv_content)

        self._assert_count(response, "processed", 1)
        self.assertIn(b"Previously incomplete ticket was classified and updated.", response.data)
        self.assertEqual(classifier.call_count, 1)
        self.assertEqual(self._saved_ticket_count(), 1)

        updated_ticket = database.get_ticket_by_id(ticket_id)
        self.assertEqual(updated_ticket[0], ticket_id)
        self.assertEqual(updated_ticket[2:7], tuple(_CLASSIFICATION.values()))
        self.assertEqual(updated_ticket[7], "In Progress")
        self.assertIn(
            "Retried subject",
            database.display_ticket_text(updated_ticket[1]),
        )
        self.assertEqual(
            database.get_csv_ticket_by_source_id(source_id)[0],
            ticket_id,
        )

    def test_existing_individual_submission_and_status_update_still_work(self):
        with patch("main.classify_ticket", return_value=_CLASSIFICATION):
            submission = self.client.post(
                "/submit",
                data={"ticket_text": "Please review this billing issue."},
            )

        self.assertEqual(submission.status_code, 200)
        self.assertIn(b"Ticket submitted", submission.data)
        saved_ticket = database.get_all_tickets()[0]
        ticket_id = saved_ticket[0]
        update = self.client.post(
            f"/ticket/{ticket_id}/status",
            data={"status": "Resolved"},
        )
        self.assertEqual(update.status_code, 302)
        self.assertEqual(database.get_ticket_by_id(ticket_id)[7], "Resolved")


if __name__ == "__main__":
    unittest.main()
