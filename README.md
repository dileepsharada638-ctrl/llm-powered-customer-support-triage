# Customer Support Ticket Triage System

A Flask application that uses Google Gemini to classify customer support
complaints, suggest replies, route tickets to support teams, and maintain a
local SQLite ticket queue. The dashboard displays metrics and charts calculated
from saved records. Users can also ask Gemini to generate synthetic tickets for
testing.

> **Portfolio/demo project:** This application is not a production-ready
> customer support platform. Review the security considerations and limitations
> before deploying it or entering real customer information.

## Problem Statement

Support teams need to understand incoming complaints, decide which issues need
attention first, and route requests to the right team. Manually triaging a
growing queue can be slow and inconsistent. This project demonstrates how an
LLM-powered workflow can organize ticket information and provide an initial
suggested response.

## Project Objectives

- Accept customer complaints through a simple web interface.
- Use Gemini to identify intent, priority, sentiment, and the appropriate team.
- Suggest a context-aware reply for support staff to review.
- Store tickets and their status in SQLite.
- Show database-backed ticket metrics, charts, and recent activity.
- Generate synthetic tickets on demand for demonstration and testing.

## Key Features

- **Gemini-powered ticket classification:** Requests structured JSON from the
  configured Gemini model and validates the response before saving it.
- **Transient API retry handling:** Retries Gemini HTTP 5xx responses up to
  three times with 2, 4, and 8 second delays. Permanent client errors such as
  invalid credentials are not retried.
- **Intent detection:** Classifies tickets as Billing, Refund, Shipping,
  Account, Technical Issue, Product Issue, or General Inquiry.
- **Priority detection:** Assigns P1, P2, or P3 based on the reported impact.
- **Sentiment analysis:** Labels a ticket Positive, Negative, or Neutral.
- **AI-generated customer replies:** Suggests a concise, context-aware reply;
  the reply is a suggestion, not a message sent to the customer.
- **Automatic support team assignment:** Maps each category to a corresponding
  team (for example, Billing to Billing Team).
- **Synthetic ticket generation:** On request, Gemini generates 20, 30, or 40
  synthetic tickets. The application validates the complete batch and appends
  it to SQLite; generation does not happen at startup.
- **Dashboard analytics and charts:** Shows ticket totals, P1/P2 counts,
  categories, assigned teams, a category doughnut chart, and priority bars.
  These values are calculated from stored tickets.
- **Ticket management:** Browse ticket history, view an individual ticket, and
  update its status (Open, In Progress, Resolved, or Closed).
- **CSV batch upload:** Upload a UTF-8 `.csv` file with `id`, `subject`, and
  `body` columns. Each valid row uses the existing Gemini classifier; completed
  IDs are skipped, while previously incomplete tickets are retried and updated
  in place. The results page reports processed, failed, and skipped rows.
- **Responsive interface:** Dark dashboard layout with navigation, flash
  messages, and loading feedback for CSV uploads and sample generation.

## Technology Stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Web application | Flask and Jinja2 templates |
| Classification and generation | Google Gemini API through the official `google-genai` SDK |
| Database | SQLite via Python's built-in `sqlite3` |
| Front end | HTML, CSS, and a small amount of JavaScript |
| Configuration | `python-dotenv` |

### Python dependencies

The application imports these third-party packages directly:

- `Flask==3.1.3`
- `google-genai>=1.0.0,<3.0.0`
- `python-dotenv==1.2.4`
- `httpx` (provided as a Google GenAI SDK dependency and used for network-error handling)

[`requirements.txt`](requirements.txt) also pins Flask's runtime dependencies:
Blinker, Click, itsdangerous, Jinja2, MarkupSafe, and Werkzeug. SQLite is part
of Python's standard library and does not need a separate package.

## System Architecture

```text
Browser
  │
  ▼
Flask routes (main.py) ───────► Jinja2 templates + static CSS
  │
  ├── POST /submit ───────────► classifier.py ──► Gemini API
  │
  ├── POST /generate-sample-tickets
  │                            └► sample_ticket_generator.py ──► Gemini API
  │
  ├── POST /upload-csv ────────► CSV validation ─► classifier.py ──► Gemini API
  │                                              └► database.py
  │
  └── Ticket operations ──────► database.py ──► support_tickets.db
                                                   │
                         Dashboard analytics ◄─────┘
```

The database is created beside `database.py` when the Flask application is
imported or started. Both customer-submitted and generated tickets use the same
SQLite table. Dashboard statistics are derived from those records.
CSV source IDs are stored as opaque SHA-256 markers in the existing `ticket_text`
field to avoid a schema change. The marker is hidden in displayed ticket text
and supports duplicate-import checks.

## Project Folder Structure

```text
customer-support-triage/
├── .env.example                 # Safe configuration template (placeholders only)
├── .gitignore                   # Excludes local secrets, environments, and databases
├── README.md
├── requirements.txt
├── main.py                      # Flask app, routes, and dashboard data
├── classifier.py                # Gemini ticket classification
├── sample_ticket_generator.py   # Gemini synthetic ticket generation and validation
├── database.py                  # SQLite initialization and ticket operations
├── gemini_retry.py              # Shared transient Gemini retry policy
├── test_database.py             # Manual database CRUD demonstration
├── test_csv_batch_upload.py     # CSV upload and ticket-route regression tests
├── test_gemini_retry.py         # Gemini retry and final-error logging tests
├── sample_tickets.csv           # Present in the workspace; not used by current routes
├── support_tickets.db            # Local runtime database; ignored by Git
├── static/
│   └── style.css
└── templates/
    ├── base.html
    ├── index.html
    ├── result.html
    ├── batch_results.html
    ├── tickets.html
    └── ticket_detail.html
```

The virtual environment and Python bytecode cache are local/generated files and
are intentionally omitted from this source tree.

## Installation (Windows)

1. Install Python 3.10 or newer and open PowerShell in the project directory.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell activation is restricted, use the virtual environment's
   interpreter directly, as shown in the next step.

3. Install the project dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   Without activation, replace `python` with
   `.\venv\Scripts\python.exe`.

## Environment Configuration

Copy the safe example file and edit the local copy:

```powershell
Copy-Item .env.example .env
```

Set the following values in `.env`:

```dotenv
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=your-available-gemini-model
FLASK_SECRET_KEY=replace-with-a-long-random-secret
```

`GEMINI_API_KEY` and `GEMINI_MODEL` are required for Gemini features.
`FLASK_SECRET_KEY` is optional in the current code; if it is omitted, the app
creates a random key at startup, so Flask sessions will not persist across
restarts. Never commit `.env` or paste a real key into source code. The checked-in
`.env.example` contains placeholders only.

## How to Run

From the activated virtual environment:

```powershell
python main.py
```

Open <http://127.0.0.1:5000/> in a browser. The app uses Flask's built-in
development server when started this way; use a production WSGI server and
appropriate deployment configuration for production.

## How to Use the Application

1. **Submit a ticket:** Enter a customer complaint on the dashboard and select
   **Classify and submit**. The app sends the complaint to Gemini, validates the
   classification response, saves the ticket, and displays the result.
2. **Generate sample tickets:** Choose 20, 30, or 40 in **Generate Sample
   Tickets** and submit the form. Gemini creates synthetic complaints and their
   classifications; after validation, they are added to the existing queue.
   The form is not submitted automatically on page refresh.
3. **Upload a CSV batch:** In **CSV Batch Upload**, drag in a `.csv` file or
   choose one with **Browse Files**. Use UTF-8 CSV with these required headers:

   ```csv
   id,subject,body
   101,Payment Issue,I was charged twice for my subscription.
   102,Login Issue,I cannot access my account.
   103,Delivery Issue,My order has not arrived.
   ```

   The upload limit is 5 MB. Empty rows, missing required values, and duplicate
   source IDs with completed classifications are counted as skipped. A prior
   incomplete ticket is retried and updated in place after successful
   classification. Malformed rows and Gemini or database errors are counted as
   failed; valid rows continue processing. The results page shows each row's
   outcome and classification.
4. **Review analytics and activity:** The dashboard uses saved database records
   for totals, category distribution, priority distribution, assigned teams,
   and recent tickets.
5. **Manage tickets:** Open **All Tickets**, select a ticket to view its
   details, and use the status form to update it.

The included `test_database.py` is a manual CRUD demonstration. It writes and
updates a record in the application's database, so do not run it against data
you need to keep. The focused CSV, route, and Gemini retry tests can be run with:

```powershell
python -m unittest -v test_csv_batch_upload test_gemini_retry
```

## Example Complaint and Classification

The following is an illustrative example of the expected output shape. Gemini's
actual classification depends on the complaint and model response.

**Complaint**

> I was charged twice for my subscription, and I need help getting the duplicate
> charge reviewed.

**Example classification**

```json
{
  "category": "Billing",
  "priority": "P2",
  "sentiment": "Negative",
  "team": "Billing Team",
  "reply": "I’m sorry about the duplicate charge. Could you share the billing date and amount so the support team can review the issue?"
}
```

## Screenshots

No screenshots are included yet. Add actual, redacted application screenshots
in these spaces before publishing the portfolio README:

- **Dashboard:** _Add a dashboard screenshot here._
- **Ticket classification result:** _Add a result-page screenshot here._
- **Ticket details and status update:** _Add a ticket-detail screenshot here._

Do not include API keys, private customer data, or other sensitive information
in screenshots.

## Security Considerations

- Keep Gemini credentials in the ignored local `.env` file or a deployment
  secret store. The `.env.example` file is safe to commit because its values are
  placeholders.
- Customer complaint text submitted for classification is sent to Google
  Gemini. Do not send sensitive or regulated data unless permitted by your
  organization's policies and the provider terms.
- CSV subjects and complaint bodies are also sent to Gemini. Upload only data
  you are authorized to share with the configured model.
- SQL operations use parameterized queries. Gemini API diagnostics redact
  recognized API-key patterns before logging.
- Sample generation asks Gemini for fictional data and rejects email and phone
  patterns in generated complaint/reply text. This is not a comprehensive
  personal-information detector; review generated content before sharing it.
- The current application has no authentication, authorization, CSRF
  protection, or rate limiting. Do not expose it publicly as-is.
- The local SQLite database is not encrypted by the application. Protect the
  file and its backups if they contain real ticket data.
- The Flask development server is for local development, not production.

## Limitations and Future Enhancements

- Classification and generation depend on Gemini availability, network access,
  model access, and quota; output can vary between requests.
- CSV rows are processed sequentially in the web request, so large batches can
  take a while; uploads are limited to 5 MB.
- The category, priority, sentiment, and team rules are fixed in the code.
- The app uses a local SQLite database and loads the ticket list without
  pagination.
- There is no user login, role management, audit history, or CSRF protection.
- `sample_tickets.csv` is present in the workspace but is not imported by the
  current application.
- Automated coverage is focused on CSV upload and ticket-route regressions;
  broader classifier, browser, and production-load testing is not included.

Possible next steps include adding automated tests, authentication and
authorization, CSRF protection, pagination, configurable triage rules, an
auditable status history, and a production deployment setup.

## Author and Project Information

- **Project:** Customer Support Ticket Triage System
- **Author:** _Add your name_
- **Purpose:** Portfolio/demo project
- **License:** Not specified

Add your preferred author profile and license information before publishing.
