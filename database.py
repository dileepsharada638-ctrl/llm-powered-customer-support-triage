"""SQLite helpers for storing and retrieving support tickets."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Mapping


# Keep the database beside this module so the app uses the same file regardless
# of the directory from which it is started.
DATABASE_PATH = Path(__file__).with_name("support_tickets.db")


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


def add_ticket(ticket_text: str, classification: Mapping[str, str]) -> int:
    """Store a ticket and its classification, then return its generated ID."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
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