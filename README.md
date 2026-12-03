# BankBot – AI Banking Chatbot and Management System

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.1.1-black?logo=flask)
![spaCy](https://img.shields.io/badge/spaCy-3.8.7-09A3D5?logo=spacy)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite)
![Status](https://img.shields.io/badge/Status-Educational%20Prototype-orange)

## Overview

BankBot is a Python-based banking web application that demonstrates conversational banking, customer dashboards, natural language processing (NLP), administrative training-data management and chatbot analytics. The application is branded as **Yesh Bank** and uses Flask to provide an interactive web interface for simulated banking services.

Customers can view account balances, recent transactions, card details, loan offerings and branch information, or interact with a chatbot to perform simulated money transfers. Administrators can inspect conversation logs, add or delete training examples and initiate NLP model retraining.

> This is an educational banking simulation, not a real banking or payment platform. The current chatbot uses keyword-based routing; a trained spaCy NLP model is included and loaded at startup but is not invoked by the chat endpoint.

## Features

### Customer banking

- Session-based login and logout with predefined demonstration accounts.
- Customer-specific account balance, account information and transaction history.
- Debit and credit card details, status and limits.
- Personal and home loan catalogue.
- Branch directory for Hyderabad, Bengaluru and Mumbai.
- Dedicated chatbot page and dashboard chat interface.
- Multi-step simulated money transfer with numeric amount, positive amount and sufficient balance checks.

### Administration

- Separate administrator dashboard with access checks.
- View the latest 50 chatbot log entries.
- View, append and delete CSV training examples.
- Launch model retraining as a background subprocess.

### NLP and analytics

- Local spaCy English model with text classification and named entity recognition (NER).
- CSV-based intent examples and entity annotations.
- Twenty-epoch model training pipeline based on `en_core_web_sm`.
- SQLite conversation logging.
- Intent distribution pie chart and top ten user queries bar chart.

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Language | Python | Application and training logic |
| Backend | Flask 3.1.1 | Routes, sessions and JSON API |
| Frontend | HTML, CSS, JavaScript, Jinja2 | Banking pages and chat interface |
| NLP | spaCy 3.8.7, en_core_web_sm | Intent classification and entity recognition training |
| Data processing | pandas 2.3.2 | CSV and log analysis |
| Database | SQLite, Python sqlite3 | Persistent conversation logs |
| Visualization | Matplotlib 3.10.6 | Analytics charts |
| Deployment | Gunicorn 23.0.0 | WSGI server on Linux |

## System Architecture

```mermaid
flowchart TD
    U[Customer] --> UI[Banking dashboard and chat UI]
    UI --> F[Flask application]
    F --> S[Session authentication]
    F --> C[Keyword rules and transfer state machine]
    C --> D[In-memory account and transaction data]
    C --> L[(SQLite conversation logs)]
    A[Administrator] --> F
    F --> T[CSV training data management]
    T --> P[spaCy training script]
    P --> M[Saved NLP model]
    M -. Loaded at startup; not used for chat inference .-> F
    L --> V[Analytics script]
    V --> G[PNG charts]
```

## Project Structure

```text
bankbot/
├── app.py                       # Flask application and banking logic
├── train.py                     # NLP training pipeline
├── db_setup.py                  # Initialize conversation log database
├── analytics.py                 # Generate analytics charts
├── requirements.txt             # Pinned Python dependencies
├── Procfile                     # Gunicorn startup configuration
├── training_and_responses.csv    # Intent, response and entity examples
├── bank_nlu_model/              # Saved spaCy pipeline and vocabulary
├── logs.db                      # Chatbot logs
├── db.sqlite3                   # Additional database; unused by app.py
├── db.sqlite3-shm               # SQLite shared-memory sidecar
├── db.sqlite3-wal               # SQLite write-ahead log sidecar
├── intent_distribution.png      # Existing analytics output
├── top_user_queries.png          # Existing analytics output
├── static/
│   └── style.css
└── templates/
    ├── base.html
    ├── index.html
    ├── login.html
    ├── dashboard.html
    ├── chatbot.html
    ├── balance.html
    ├── transactions.html
    ├── loans.html
    ├── cards.html
    ├── branches.html
    ├── admin_home.html
    ├── admin_logs.html
    └── admin_training.html
```

## Installation and Setup

Python 3.11 is a recommended starting environment for the pinned dependencies (not a verified repository requirement). Git and internet access are needed for initial installation. Run commands from the repository root because the model and training scripts use relative paths.

### 1. Clone the repository

```bash
git clone https://github.com/yeshwanthreddyar/bankbot.git
cd bankbot
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

The supplied requirements file is UTF-16 encoded and includes packages beyond those used by the application. If installation from it fails, use the minimal application dependencies below.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Minimal alternative:

```bash
python -m pip install Flask==3.1.1 spacy==3.8.7 pandas==2.3.2 matplotlib==3.10.6
python -m spacy download en_core_web_sm
```

The saved `bank_nlu_model/` is already included. The base English model is required for retraining, not for loading the bundled model.

### 4. Initialize the database

```bash
python db_setup.py
```

This creates the `logs` table if it does not exist. Existing logs are retained.

### 5. Start the application

```bash
python app.py
```

Open **http://127.0.0.1:8080** in a browser.

The application does not require an external AI API key. It binds to `0.0.0.0:8080`; use only on a trusted local development environment.

## Usage

Use the predefined demo customer or administrator accounts defined in `app.py`. Credentials are deliberately not repeated here. Replace hardcoded credentials and the Flask secret key before exposing the application to other users.

After customer login, open the dashboard or chatbot and try:

| Example message | Expected behavior |
| --- | --- |
| What is my balance? | Display current simulated account balance |
| Show my transactions | Display up to five recent transactions |
| Transfer money | Start the multi-step transfer conversation |
| Tell me about loans | Display available loan categories |
| Show my cards | Return a generic card response |
| Where are your branches? | List supported branch cities |

### Transfer workflow

1. Enter `transfer money` in the chatbot.
2. Enter a fictional recipient account number when prompted.
3. Enter a positive numeric amount, for example `500`.
4. The application checks the sender's balance, deducts the amount and inserts a simulated debit transaction.
5. The chatbot returns the updated balance.

The recipient is not credited, recipient account numbers are not validated, and no real funds are transferred. Changes are held in process memory and reset when the server restarts.

## NLP Model Training

The training dataset contains 48 data rows (excluding the header), covering 11 intent labels: `greet`, `goodbye`, `check_balance`, `transfer_money`, `loan_inquiry`, `transaction_inquiry`, `branch_locator`, `thanks`, `card_inquiry`, `block_card` and `out_of_scope`.

The CSV schema is:

```csv
text,intent,response,entities
```

Entity annotations use `LABEL:value` with multiple annotations separated by `|`. The training script locates annotated values within the example text to create character offsets.

The pipeline loads `en_core_web_sm`, adds a `textcat` component, registers intent labels and trains text classification and NER for 20 epochs. Custom entity labels include `MONEY`, `ACCOUNT_NUMBER` and `PERSON` (also present in the base model). The resulting pipeline is saved to `bank_nlu_model/`.

To retrain:

```bash
python -m spacy download en_core_web_sm
python train.py
```

**Important:** Back up the existing model first. The script deletes the previous model directory before training. Restart the Flask application after successful retraining to reload the model. The current API does not call the model or use the loaded CSV response dictionary for inference. No held-out evaluation or verified accuracy metric is supplied.

## Database and Analytics

`logs.db` contains the active `logs` table:

| Column | Type | Description |
| --- | --- | --- |
| id | INTEGER | Auto-incrementing primary key |
| user_message | TEXT | Submitted chat message |
| intent | TEXT | Logged category |
| entities | TEXT | Serialized entity list |
| bot_response | TEXT | Chatbot reply |
| timestamp | DATETIME | Default current timestamp |

Normal replies are logged as `chatbot`; completed transfers are logged as `transfer_money`. Intermediate transfer prompts are not logged. The additional `db.sqlite3` is not used by the current Flask application.

Generate charts after collecting conversation logs:

```bash
python analytics.py
```

### Intent distribution

![Intent distribution](intent_distribution.png)

### Top user queries

![Top user queries](top_user_queries.png)

These are repository analytics images, not model accuracy or benchmark results. Regenerate them with your own sanitized demonstration logs if needed.

## Application Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Landing page |
| GET, POST | `/login` | Login |
| GET | `/logout` | Clear session |
| GET | `/dashboard` | Customer dashboard |
| GET | `/balance` | Account balance |
| GET | `/transactions` | Transaction history |
| GET | `/loans` | Loan catalogue |
| GET | `/cards` | Card information |
| GET | `/branches` | Branch directory |
| GET | `/chatbot` | Chat interface |
| POST | `/api/chat` | Process a chat message |
| GET | `/admin` | Administrator dashboard |
| GET | `/admin/logs` | Latest 50 logs |
| GET, POST | `/admin/training` | View and append training data |
| POST | `/admin/training/delete/<row_index>` | Delete CSV row |
| POST | `/admin/retrain` | Launch retraining |

### Chat API

The endpoint requires an authenticated customer session. The browser sends JSON to `POST /api/chat`:

```json
{"message": "What is my balance?"}
```

Illustrative response (balance depends on the active account):

```json
{"reply": "💰 Your current balance is ₹75000.00"}
```

## Deployment

The repository includes a `Procfile`:

```text
web: gunicorn app:app
```

On Linux, install Gunicorn and start the WSGI application:

```bash
python -m pip install gunicorn==23.0.0
gunicorn --bind 0.0.0.0:8080 app:app
```

This is a demonstration startup command, not a production deployment recommendation. Gunicorn is not a native Windows server. Use `python app.py` for local Windows development. No live deployment is verified.

## Current Limitations and Future Enhancements

- Integrate spaCy intent predictions, confidence thresholds and entity extraction into the chat endpoint.
- Replace hardcoded users and secret key with hashed passwords and environment-based configuration.
- Add CSRF protection, rate limiting, secure session configuration and transaction confirmation/OTP.
- Store accounts and transactions in a persistent database with atomic debit and credit operations; use decimal currency arithmetic and validate finite amounts.
- Validate recipient accounts and correct transaction running-balance calculations.
- Return customer-specific card status in chat instead of a generic active-card response.
- Fix admin stylesheet references (`styles.css` versus the supplied `style.css`) and dashboard user context.
- Preserve the CSV header, align admin-added rows with the entity schema, and make retraining atomic with visible status and error logs.
- Add automated tests, model evaluation and sanitized analytics; exclude sensitive logs and database sidecars from version control.

## Author

GitHub: [yeshwanthreddyar](https://github.com/yeshwanthreddyar)

Repository: [bankbot](https://github.com/yeshwanthreddyar/bankbot)

## License

No license file is included in the reviewed repository snapshot. Contact the repository owner for reuse permissions.
