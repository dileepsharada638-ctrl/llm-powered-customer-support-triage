
import database

# Create the database table
database.initialize_db()

# Sample classification
classification = {
    "category": "Billing",
    "priority": "P2",
    "sentiment": "Negative",
    "team": "Billing Team",
    "reply": "We will investigate your billing issue."
}

# Insert a ticket
ticket_id = database.add_ticket(
    "I was charged twice for my subscription.",
    classification
)

print("Created ticket ID:", ticket_id)

# Retrieve all tickets
tickets = database.get_all_tickets()

print("\nAll tickets:")
for ticket in tickets:
    print(ticket)

# Retrieve one ticket
print("\nIndividual ticket:")
print(database.get_ticket_by_id(ticket_id))

# Update status
updated = database.update_ticket_status(ticket_id, "Closed")

print("\nStatus updated:", updated)

