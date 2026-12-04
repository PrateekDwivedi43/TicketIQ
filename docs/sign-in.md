# GitHub sign-in

With sign-in on, each person sees and deletes only the tickets they saved. Analysis and search
still work without an account. Connect the database first ([supabase.md](supabase.md)).

## 1. Values from Supabase

In your project's settings, copy:

- **Project URL**: `https://PROJECTREF.supabase.co`
- **Publishable key**: starts with `sb_publishable_`. It is public by design.

Never use the secret or `service_role` key here; the server refuses to start with one.

## 2. Register the GitHub OAuth app

1. In Supabase, **Authentication → Sign In / Providers → GitHub**. Copy the **Callback URL**
   shown there (`https://PROJECTREF.supabase.co/auth/v1/callback`).
2. At https://github.com/settings/developers, choose **New OAuth App**:
   - Application name: `TicketIQ`
   - Homepage URL: your live address
   - Authorization callback URL: the Supabase callback URL from step 1
   - Leave **Enable Device Flow** off.
3. Create it, copy the **Client ID**, then **Generate a new client secret**.
4. Back in Supabase, turn GitHub on, paste the Client ID and secret, and save. The secret goes
   only here.

Under the same providers list, turn **Email** off so GitHub is the only way in.

## 3. Allow the return addresses

**Authentication → URL Configuration**:

- Site URL: your live address, for example `https://ticketiq-y9nl.onrender.com/`
- Redirect URLs, add both: the live address and `http://127.0.0.1:8000/`

The addresses must match exactly, including the final `/`. Open the app locally with
`127.0.0.1`, not `localhost`.

## 4. Run locally

Add to `.env`:

```
TICKETIQ_SUPABASE_URL=https://PROJECTREF.supabase.co
TICKETIQ_SUPABASE_KEY=sb_publishable_...
```

```powershell
python -m ticketiq.api.auth     # expect: sign-in keys: 1 found (or more)
.\run.ps1
```

Tickets saved before sign-in was configured have no owner and are not shown to signed-in users.

## 5. Turn it on for the live site

In Render, add under **Environment**: `TICKETIQ_DATABASE_URL` (the Session pooler string),
`TICKETIQ_SUPABASE_URL` and `TICKETIQ_SUPABASE_KEY`. Then publish the new release:

```powershell
python scripts/build_release.py
cd dist\ticketiq-release
git add -A
git commit -m "Add GitHub sign-in"
git push
cd ..\..
```

`TICKETIQ_LIBPQ_DIR` is for Windows only; do not add it in Render.

## How access is enforced

- The browser gets a token from Supabase (PKCE flow) and sends it with each private request.
- The server verifies the signature with the project's public keys, plus issuer, audience,
  expiry and role. It holds no signing secret.
- Every ticket query is filtered by the verified user id; another user's ticket returns 404.
  This is enforced **by the application**: it connects as the table owner, so row level security
  only blocks Supabase's own web API.
- Each user can keep 500 tickets and delete one or all of them.

Not covered: deleting the sign-in account itself (do it in the Supabase dashboard), roles, and
organisations. The token is kept in the browser's local storage.
