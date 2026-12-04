# Connecting Supabase

Used in local mode to keep tickets and feedback. The public demo stores nothing and does not
connect, so Render needs no database settings yet.

## 1. Create the project

1. At https://supabase.com, create a project. Pick the region nearest you.
2. Set a strong database password and keep it in a password manager.

## 2. Get the connection string

In the project, choose **Connect**, then the **Direct (Connection string)** tab, set the
connection method to **Session pooler**, and copy the URI. Ignore the **Framework** tab: it is
for JavaScript apps.

The tab is called Direct, but do not pick the **Direct connection** method inside it: that one
needs IPv6, which Render does not offer.

## 3. Create `.env`

In the project folder (Git ignores this file):

```
TICKETIQ_DATABASE_URL=postgresql://postgres.PROJECTREF:PASSWORD@HOST.pooler.supabase.com:5432/postgres
# Windows with this project's conda environment: where libpq.dll is
TICKETIQ_LIBPQ_DIR=C:\Program Files\PostgreSQL\18\bin
```

Replace the password placeholder. Symbols in a password must be percent-encoded (`@` is `%40`,
`#` is `%23`). TLS is switched on automatically for Supabase hosts.

Never commit this file or paste the string into a chat or an issue.

## 4. Check, then run

```powershell
conda activate ml
python -m ticketiq.database.check
```

Expected: the host name, `schema revision: 0002`, three tables, and
`row level security: on for every table`. Then `.\run.ps1`, save a ticket, restart, and
confirm it is still listed.

## Notes

- **Row level security** is on with no policies, so Supabase's own web API can read nothing.
  This application connects as the table owner.
- **Free projects pause** when unused. The server still starts and analyses tickets;
  `/health` reports `"database": "unavailable"` and saved-ticket pages return an error until
  the project is resumed.
- **Schema changes** are migrations in `src/ticketiq/database/migrations/versions`, applied on
  first use. A new table must enable row level security.
