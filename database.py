"""SQLite helpers for storing and retrieving support tickets."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Mapping


# Keep the database beside this module so the app uses the same file regardless
# of the directory from which it is started.
DATABASE_PATH = Path(__file__).with_name("support_tickets.db")
_CSV_SOURCE_MARKER_PREFIX = "[[CSV_SOURCE_ID_SHA256:"


def _csv_source_marker(source_id: str) -> str:
    """Create a stable, opaque marker for identifying an imported CSV row."""
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()
    return f"{_CSV_SOURCE_MARKER_PREFIX}{digest}]]\n"


def get_csv_ticket_by_source_id(source_id: str) -> tuple | None:
    """Return a CSV ticket ID and classification values, if the source ID exists."""
    marker = _csv_source_marker(source_id)
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        cursor = connection.execute(
            """
            SELECT id, category, priority, sentiment, team, reply
            FROM tickets
            WHERE instr(ticket_text, ?) = 1
            ORDER BY CASE
                WHEN category IS NOT NULL AND TRIM(category) <> ''
                 AND priority IS NOT NULL AND TRIM(priority) <> ''
                 AND sentiment IS NOT NULL AND TRIM(sentiment) <> ''
                 AND team IS NOT NULL AND TRIM(team) <> ''
                 AND reply IS NOT NULL AND TRIM(reply) <> ''
                THEN 0
                ELSE 1
            END, id
            LIMIT 1
            """,
            (marker,),
        )
        return cursor.fetchone()


def csv_source_id_exists(source_id: str) -> bool:
    """Return whether a CSV source ID has already been saved in the tickets table."""
    return get_csv_ticket_by_source_id(source_id) is not None


def format_csv_ticket_text(source_id: str, subject: str, body: str) -> str:
    """Store the source ID marker with the subject and complaint in the existing field."""
    return f"{_csv_source_marker(source_id)}Subject: {subject}\n\n{body}"


def display_ticket_text(ticket_text: str) -> str:
    """Hide the internal CSV source marker when displaying an imported ticket."""
    if ticket_text.startswith(_CSV_SOURCE_MARKER_PREFIX):
        _, separator, visible_text = ticket_text.partition("\n")
        if separator:
            return visible_text
    return ticket_text


def _insert_ticket(
    connection,
    ticket_text: str,
    classification: Mapping[str, str],
) -> int:
    """Insert a ticket using an open connection and return its generated ID."""
    cursor = connection.execute(
        """
        INSERT INTO tickets
            (ticket_text, category, priority, sentiment, team, reply)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            ticket_text,
            classification["category"],
            classification["priority"],
            classification["sentiment"],
            classification["team"],
            classification["reply"],
        ),
    )
    return cursor.lastrowid


def initialize_db() -> None:
    """Create the tickets table if it does not already exist."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_text TEXT NOT NULL,
                    category TEXT,
                    priority TEXT,
                    sentiment TEXT,
                    team TEXT,
                    reply TEXT,
                    status TEXT DEFAULT 'Open',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )


def add_ticket(
    ticket_text: str,
    classification: Mapping[str, str],
    csv_source_id: str | None = None,
) -> int | None:
    """Store a ticket, optionally ensuring a CSV source ID is unique."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            if csv_source_id is not None:
                marker = _csv_source_marker(csv_source_id)
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT 1 FROM tickets WHERE instr(ticket_text, ?) = 1 LIMIT 1",
                    (marker,),
                ).fetchone()
                if existing is not None:
                    return None
            return _insert_ticket(connection, ticket_text, classification)


def update_csv_ticket_classification(
    ticket_id: int,
    ticket_text: str,
    classification: Mapping[str, str],
) -> bool:
    """Fill an incomplete imported ticket without overwriting a completed one."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                """
                UPDATE tickets
                SET ticket_text = ?, category = ?, priority = ?, sentiment = ?,
                    team = ?, reply = ?
                WHERE id = ?
                  AND (
                    category IS NULL OR TRIM(category) = ''
                    OR priority IS NULL OR TRIM(priority) = ''
                    OR sentiment IS NULL OR TRIM(sentiment) = ''
                    OR team IS NULL OR TRIM(team) = ''
                    OR reply IS NULL OR TRIM(reply) = ''
                  )
                """,
                (
                    ticket_text,
                    classification["category"],
                    classification["priority"],
                    classification["sentiment"],
                    classification["team"],
                    classification["reply"],
                    ticket_id,
                ),
            )
            return cursor.rowcount > 0


def get_all_tickets() -> list:
    """Return all tickets as rows, with the newest tickets first."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        cursor = connection.execute(
            "SELECT * FROM tickets ORDER BY created_at DESC, id DESC"
        )
        return cursor.fetchall()


def get_ticket_by_id(ticket_id: int):
    """Return one ticket row by ID, or None if the ID does not exist."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        cursor = connection.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        )
        return cursor.fetchone()


def update_ticket_status(ticket_id: int, status: str) -> bool:
    """Update a ticket's status; return False if no ticket has that ID."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                "UPDATE tickets SET status = ? WHERE id = ?",
                (status, ticket_id),
            )
            return cursor.rowcount > 0