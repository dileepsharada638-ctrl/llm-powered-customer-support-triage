"""Flask application for customer support ticket triage."""

import csv
import io
import os
import secrets
import sqlite3
from collections import Counter
from datetime import datetime

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from dotenv import load_dotenv

from classifier import TicketClassificationError, classify_ticket
from database import (
    add_ticket,
    display_ticket_text,
    format_csv_ticket_text,
    get_csv_ticket_by_source_id,
    get_all_tickets,
    get_ticket_by_id,
    initialize_db,
    update_csv_ticket_classification,
    update_ticket_status,
)
from sample_ticket_generator import (
    SampleTicketGenerationError,
    generate_sample_tickets as generate_synthetic_tickets,
)


load_dotenv()

app = Flask(__name__)
# Set FLASK_SECRET_KEY in the environment to keep sessions valid across restarts.
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

# Create the database table as soon as the application is loaded.
try:
    initialize_db()
except sqlite3.Error:
    app.logger.exception("Could not initialize the support ticket database.")
    raise


_TICKET_FIELDS = (
    "id",
    "ticket_text",
    "category",
    "priority",
    "sentiment",
    "team",
    "reply",
    "status",
    "created_at",
)

_CATEGORY_COLORS = (
    "#8b5cf6",
    "#3b82f6",
    "#06b6d4",
    "#22c55e",
    "#f59e0b",
    "#ec4899",
    "#a3e635",
)
_CSV_REQUIRED_COLUMNS = {"id", "subject", "body"}
_MAX_CSV_UPLOAD_BYTES = 5 * 1024 * 1024


class CsvUploadError(Exception):
    """Raised when an uploaded CSV cannot be safely read or validated."""


def _read_csv_upload(upload):
    """Read a small UTF-8 CSV and validate its header before row processing."""
    if upload is None or not upload.filename:
        raise CsvUploadError("Choose a CSV file to upload.")
    if os.path.splitext(upload.filename)[1].lower() != ".csv":
        raise CsvUploadError("Only files with a .csv extension are accepted.")

    content = upload.stream.read(_MAX_CSV_UPLOAD_BYTES + 1)
    if len(content) > _MAX_CSV_UPLOAD_BYTES:
        raise CsvUploadError("The CSV file must be 5 MB or smaller.")
    if not content.strip():
        raise CsvUploadError("The selected CSV file is empty.")

    try:
        csv_text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise CsvUploadError("The CSV file must use UTF-8 text encoding.") from error

    try:
        reader = csv.reader(io.StringIO(csv_text, newline=""), strict=True)
        raw_headers = next(reader, None)
        if not raw_headers:
            raise CsvUploadError("The CSV file is missing its header row.")

        headers = [header.strip().casefold() for header in raw_headers]
        if any(not header for header in headers):
            raise CsvUploadError("The CSV header contains an empty column name.")
        if len(headers) != len(set(headers)):
            raise CsvUploadError("The CSV header contains duplicate column names.")

        missing_columns = _CSV_REQUIRED_COLUMNS.difference(headers)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise CsvUploadError(f"The CSV is missing required columns: {missing}.")

        rows = [(reader.line_num, row) for row in reader]
    except csv.Error as error:
        raise CsvUploadError("The CSV file is malformed and could not be read.") from error

    if not rows:
        raise CsvUploadError("The CSV contains a header but no ticket rows.")

    return headers, rows


def _csv_result_row(
    row_number,
    source_id="",
    subject="",
    status="Skipped",
    message="",
    ticket_id=None,
    classification=None,
):
    """Build a consistent result item for the batch results template."""
    classification = classification or {}
    return {
        "row_number": row_number,
        "source_id": source_id[:128],
        "subject": subject,
        "status": status,
        "message": message,
        "ticket_id": ticket_id,
        "category": classification.get("category", ""),
        "priority": classification.get("priority", ""),
        "sentiment": classification.get("sentiment", ""),
        "team": classification.get("team", ""),
        "reply": classification.get("reply", ""),
    }


def _csv_ticket_has_classification(ticket):
    """Return whether a stored CSV ticket has every classification field."""
    return all(
        isinstance(value, str) and value.strip()
        for value in ticket[1:]
    )


def _csv_ticket_classification(ticket):
    """Map stored CSV classification values to result-template fields."""
    return dict(
        zip(("category", "priority", "sentiment", "team", "reply"), ticket[1:])
    )


def _ticket_to_dict(ticket):
    """Convert a database row into named fields for use in templates."""
    ticket_data = dict(zip(_TICKET_FIELDS, ticket))
    ticket_data["ticket_text"] = display_ticket_text(ticket_data["ticket_text"])
    return ticket_data


def _build_dashboard_data(ticket_rows):
    """Calculate dashboard metrics and chart series from stored ticket rows."""
    tickets = [_ticket_to_dict(row) for row in ticket_rows]
    categories = Counter(ticket["category"] or "Uncategorized" for ticket in tickets)
    priorities = Counter(ticket["priority"] or "Other" for ticket in tickets)
    teams = Counter(ticket["team"] for ticket in tickets if ticket["team"])
    total_tickets = len(tickets)

    sorted_categories = sorted(categories.items(), key=lambda item: (-item[1], item[0]))
    category_data = []
    start = 0.0
    for index, (category, count) in enumerate(sorted_categories):
        end = 100.0 if index == len(sorted_categories) - 1 else start + count * 100 / total_tickets
        category_data.append(
            {
                "name": category,
                "count": count,
                "color": _CATEGORY_COLORS[index % len(_CATEGORY_COLORS)],
                "start": round(start, 2),
                "end": round(end, 2),
            }
        )
        start = end

    priority_names = ["P1", "P2", "P3"]
    if any(priority not in priority_names for priority in priorities):
        priority_names.append("Other")
    priority_colors = {"P1": "#fb7185", "P2": "#fbbf24", "P3": "#34d399", "Other": "#94a3b8"}
    priority_data = [
        {
            "name": priority,
            "count": priorities.get(priority, 0),
            "percentage": round(priorities.get(priority, 0) * 100 / total_tickets, 1)
            if total_tickets
            else 0,
            "color": priority_colors[priority],
        }
        for priority in priority_names
    ]

    return {
        "dashboard_stats": {
            "total_tickets": total_tickets,
            "urgent_tickets": priorities.get("P1", 0) + priorities.get("P2", 0),
            "total_categories": len(categories),
            "active_teams": len(teams),
        },
        "category_data": category_data,
        "priority_data": priority_data,
        "team_data": [
            {"name": team, "count": count}
            for team, count in sorted(teams.items(), key=lambda item: (-item[1], item[0]))
        ],
        "recent_tickets": tickets[:6],
        "dashboard_error": False,
    }


@app.context_processor
def inject_current_date():
    """Make the current date available to the shared dashboard header."""
    current_date = datetime.now()
    return {
        "current_date": current_date.strftime("%A, %B %d, %Y"),
        "current_date_iso": current_date.date().isoformat(),
    }


@app.get("/")
def home():
    """Display the dashboard and complaint submission form."""
    try:
        dashboard_data = _build_dashboard_data(get_all_tickets())
    except sqlite3.Error:
        app.logger.exception("Could not load dashboard ticket data.")
        flash("Dashboard statistics are temporarily unavailable.", "error")
        dashboard_data = {
            "dashboard_stats": None,
            "category_data": [],
            "priority_data": [],
            "team_data": [],
            "recent_tickets": [],
            "dashboard_error": True,
        }

    return render_template("index.html", **dashboard_data)


@app.post("/upload-csv")
def upload_csv():
    """Classify and save valid CSV complaints independently, reporting each result."""
    try:
        headers, rows = _read_csv_upload(request.files.get("csv_file"))
    except CsvUploadError as error:
        flash(str(error), "error")
        return redirect(url_for("home"))

    processed_count = 0
    failed_count = 0
    skipped_count = 0
    seen_source_ids = set()
    results = []

    for row_number, values in rows:
        if not values or all(not value.strip() for value in values):
            skipped_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    status="Skipped",
                    message="Empty row.",
                )
            )
            continue

        if len(values) != len(headers):
            failed_count += 1
            id_index = headers.index("id")
            subject_index = headers.index("subject")
            source_id = values[id_index].strip() if len(values) > id_index else ""
            subject = values[subject_index].strip() if len(values) > subject_index else ""
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id.strip(),
                    subject=subject.strip(),
                    status="Failed",
                    message="The row has a different number of values than the header.",
                )
            )
            continue

        row = dict(zip(headers, values))
        source_id = row["id"].strip()
        subject = row["subject"].strip()
        body = row["body"].strip()

        missing_values = [
            field
            for field, value in (("id", source_id), ("subject", subject), ("body", body))
            if not value
        ]
        if missing_values:
            skipped_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    message=f"Missing required value(s): {', '.join(missing_values)}.",
                )
            )
            continue

        if len(source_id) > 128 or any(ord(character) < 32 for character in source_id):
            failed_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    status="Failed",
                    message="The CSV ID is invalid or too long.",
                )
            )
            continue

        if source_id in seen_source_ids:
            skipped_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    message="Duplicate CSV ID in this file.",
                )
            )
            continue
        seen_source_ids.add(source_id)

        try:
            existing_ticket = get_csv_ticket_by_source_id(source_id)
        except sqlite3.Error:
            app.logger.exception("Could not check the CSV ID on row %s.", row_number)
            failed_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    status="Failed",
                    message="Could not check for duplicate IDs due to a database error.",
                )
            )
            continue

        if existing_ticket is not None and _csv_ticket_has_classification(
            existing_ticket
        ):
            skipped_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    message="This CSV ID has already been classified and saved.",
                    ticket_id=existing_ticket[0],
                    classification=_csv_ticket_classification(existing_ticket),
                )
            )
            continue

        complaint = f"Subject: {subject}\n\n{body}"
        try:
            classification = classify_ticket(complaint)
        except TicketClassificationError as error:
            app.logger.warning(
                "Gemini classification failed for CSV row %s (%s).",
                row_number,
                type(error).__name__,
            )
            failed_count += 1
            results.append(
                _csv_result_row(
                    row_number,
                    source_id=source_id,
                    subject=subject,
                    status="Failed",
                    message=str(error),
                )
            )
            continue

        stored_text = format_csv_ticket_text(source_id, subject, body)

        if existing_ticket is not None:
            try:
                updated = update_csv_ticket_classification(
                    existing_ticket[0],
                    stored_text,
                    classification,
                )
            except sqlite3.Error:
                app.logger.exception(
                    "Could not update the incomplete CSV ticket on row %s.",
                    row_number,
                )
                failed_count += 1
                results.append(
                    _csv_result_row(
                        row_number,
                        source_id=source_id,
                        subject=subject,
                        status="Failed",
                        message="The existing ticket could not be updated.",
                    )
                )
                continue

            if not updated:
                try:
                    latest_ticket = get_csv_ticket_by_source_id(source_id)
                except sqlite3.Error:
                    app.logger.exception(
                        "Could not recheck the CSV ticket on row %s.",
                        row_number,
                    )
                    failed_count += 1
                    results.append(
                        _csv_result_row(
                            row_number,
                            source_id=source_id,
                            subject=subject,
                            status="Failed",
                            message="Could not verify the existing ticket after updating.",
                        )
                    )
                    continue

                if latest_ticket is not None and _csv_ticket_has_classification(
                    latest_ticket
                ):
                    skipped_count += 1
                    results.append(
                        _csv_result_row(
                            row_number,
                            source_id=source_id,
                            subject=subject,
                            message="This CSV ID has already been classified and saved.",
                            ticket_id=latest_ticket[0],
                            classification=_csv_ticket_classification(latest_ticket),
                        )
                    )
                else:
                    failed_count += 1
                    results.append(
                        _csv_result_row(
                            row_number,
                            source_id=source_id,
                            subject=subject,
                            status="Failed",
                            message="The existing incomplete ticket could not be updated.",
                        )
                    )
                continue

            ticket_id = existing_ticket[0]
            saved_message = "Previously incomplete ticket was classified and updated."
        else:
            try:
                ticket_id = add_ticket(
                    stored_text,
                    classification,
                    csv_source_id=source_id,
                )
            except sqlite3.Error:
                app.logger.exception(
                    "Could not save the CSV ticket on row %s.",
                    row_number,
                )
                failed_count += 1
                results.append(
                    _csv_result_row(
                        row_number,
                        source_id=source_id,
                        subject=subject,
                        status="Failed",
                        message="The ticket could not be saved to the database.",
                    )
                )
                continue

            if ticket_id is None:
                skipped_count += 1
                results.append(
                    _csv_result_row(
                        row_number,
                        source_id=source_id,
                        subject=subject,
                        message="This CSV ID was imported by another request.",
                    )
                )
                continue
            saved_message = "Ticket classified and saved."

        processed_count += 1
        results.append(
            _csv_result_row(
                row_number,
                source_id=source_id,
                subject=subject,
                status="Processed",
                message=saved_message,
                ticket_id=ticket_id,
                classification=classification,
            )
        )

    return render_template(
        "batch_results.html",
        results=results,
        processed_count=processed_count,
        failed_count=failed_count,
        skipped_count=skipped_count,
    )


@app.post("/generate-sample-tickets")
def generate_sample_tickets_route():
    """Generate synthetic tickets with Gemini and save them without replacing data."""
    try:
        ticket_count = int(request.form.get("ticket_count", ""))
    except (TypeError, ValueError):
        flash("Choose 20, 30, or 40 sample tickets to generate.", "error")
        return redirect(url_for("home"))

    if ticket_count not in (20, 30, 40):
        flash("Choose 20, 30, or 40 sample tickets to generate.", "error")
        return redirect(url_for("home"))

    try:
        generated_tickets = generate_synthetic_tickets(ticket_count)
    except SampleTicketGenerationError as error:
        app.logger.warning("Sample ticket generation failed: %s", error)
        flash(str(error), "error")
        return redirect(url_for("home"))

    saved_count = 0
    try:
        for ticket in generated_tickets:
            add_ticket(ticket["ticket_text"], ticket)
            saved_count += 1
    except sqlite3.Error:
        app.logger.exception(
            "Could not save generated sample tickets (%s of %s saved).",
            saved_count,
            ticket_count,
        )
        if saved_count:
            flash(
                f"Only {saved_count} of {ticket_count} generated tickets were saved. "
                "Existing tickets were not changed.",
                "error",
            )
        else:
            flash("We couldn't save the generated tickets. Please try again.", "error")
        return redirect(url_for("home"))

    flash(
        f"Generated and saved {saved_count} synthetic tickets with Gemini.",
        "success",
    )
    return redirect(url_for("home"))


@app.post("/submit")
def submit_ticket():
    """Validate, classify, and save a ticket submitted from the form."""
    ticket_text = request.form.get("ticket_text", "").strip()
    if not ticket_text:
        flash("Please enter a complaint before submitting.", "error")
        return redirect(url_for("home"))

    try:
        classification = classify_ticket(ticket_text)
    except TicketClassificationError as error:
        app.logger.warning("Ticket classification failed: %s", error)
        flash(str(error), "error")
        return redirect(url_for("home"))

    try:
        ticket_id = add_ticket(ticket_text, classification)
    except sqlite3.Error:
        app.logger.exception("Could not save the submitted support ticket.")
        flash("We couldn't save your ticket. Please try again.", "error")
        return redirect(url_for("home"))

    return render_template(
        "result.html",
        ticket_id=ticket_id,
        ticket_text=ticket_text,
        classification=classification,
        **classification
    )


@app.get("/tickets")
def tickets():
    """Display all saved tickets, newest first."""
    try:
        ticket_rows = get_all_tickets()
    except sqlite3.Error:
        app.logger.exception("Could not retrieve support tickets.")
        flash("We couldn't load the tickets. Please try again.", "error")
        return redirect(url_for("home"))

    return render_template(
        "tickets.html",
        tickets=[_ticket_to_dict(ticket) for ticket in ticket_rows],
    )


@app.get("/ticket/<int:ticket_id>")
def ticket_detail(ticket_id):
    """Display one ticket, or return a 404 response if it does not exist."""
    try:
        ticket = get_ticket_by_id(ticket_id)
    except sqlite3.Error:
        app.logger.exception("Could not retrieve ticket %s.", ticket_id)
        flash("We couldn't load that ticket. Please try again.", "error")
        return redirect(url_for("home"))

    if ticket is None:
        abort(404)

    return render_template("ticket_detail.html", ticket=_ticket_to_dict(ticket))


@app.post("/ticket/<int:ticket_id>/status")
def change_ticket_status(ticket_id):
    """Update a ticket's status from its detail page."""
    status = request.form.get("status", "").strip()
    if not status:
        flash("Please choose a status.", "error")
        return redirect(url_for("ticket_detail", ticket_id=ticket_id))

    try:
        updated = update_ticket_status(ticket_id, status)
    except sqlite3.Error:
        app.logger.exception("Could not update ticket %s.", ticket_id)
        flash("We couldn't update that ticket. Please try again.", "error")
        return redirect(url_for("ticket_detail", ticket_id=ticket_id))

    if not updated:
        abort(404)

    flash("Ticket status updated.", "success")
    return redirect(url_for("ticket_detail", ticket_id=ticket_id))


if __name__ == "__main__":
    app.run()