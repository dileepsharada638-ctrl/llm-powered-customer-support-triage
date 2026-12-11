"""Flask application for customer support ticket triage."""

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
    get_all_tickets,
    get_ticket_by_id,
    initialize_db,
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


def _ticket_to_dict(ticket):
    """Convert a database row into named fields for use in templates."""
    return dict(zip(_TICKET_FIELDS, ticket))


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