# Getting Bengaluru street photos from Mapillary (Route 3)

Mapillary is a free, crowd-sourced collection of street-level photos with GPS. The project's
**CollectorAgent** downloads them directly; you only need a free **client token**. You don't have
to send any images to anyone.

## 1. Create a Mapillary account (2 minutes)

1. Go to <https://www.mapillary.com> → **Sign up** (top right). An email address is enough.
2. Confirm the email Mapillary sends you, then log in.

## 2. Register an "application" to get a client token (3 minutes)

1. Open <https://www.mapillary.com/dashboard/developers> while logged in.
2. Click **Register application** (wording may differ slightly) and fill in:

   | field | what to enter |
   |---|---|
   | Name | `Bengaluru safest route (EL project)` |
   | Description | `Academic project: detect potholes and speed breakers in street photos for route planning` |
   | Website | any URL you have, e.g. your college or GitHub page |
   | Callback URL | `https://localhost` (not used by this project, but the form needs one) |
   | Permissions / scopes | tick **Read** only. Write and Upload are not needed |

3. Save. Your application now appears in the list. Open it (**View**) and you will see three values:
   - **Client ID**: a number, not needed;
   - **Client token**: starts with `MLY|`. **This is the one you need**;
   - **Client secret**: not needed. Don't use it.

## 3. Save the token on your computer (never in chat)

The token is like a password for your app, so don't paste it into chat, a report, slides or email.
Save it in a file that only the project reads:

1. In the project folder there is a folder **`.secrets`** (with a README).
2. Create a file there named **`mapillary_token.txt`**. In Notepad, use *File → Save as* and set
   *Save as type* to *All files* so it doesn't become `.txt.txt`.
3. Paste the client token (the whole `MLY|...` line) into it, nothing else, and save.

Or from PowerShell, replacing `PASTE_TOKEN_HERE` (the quotes matter because of the `|`):

```powershell
Set-Content -Path ".secrets\mapillary_token.txt" -Value 'PASTE_TOKEN_HERE' -NoNewline
```

If the token ever leaks, delete the application in the dashboard and register a new one.

## 4. Check it works (downloads nothing)

```powershell
.venv\Scripts\python scripts\hazard_agents.py mapillary-check --place "Koramangala"
```

You should see `token found (MLY|..., NN characters; not shown)` and
`OK: Mapillary answered. Koramangala: N photos available`.

## 5. Collect photos, detect hazards, review, map

```powershell
.venv\Scripts\python scripts\hazard_agents.py collect --place "Koramangala" --limit 100
.venv\Scripts\python scripts\hazard_agents.py review
.venv\Scripts\python scripts\hazard_agents.py map
.venv\Scripts\python scripts\run_safest.py --from "Koramangala" --to "Jayanagar"
```

- `collect` gets up to `--limit` photos spread over the area: at least 25 m apart (`--spacing`),
  taken since 2023 (`--since`), panoramas skipped, newest first. It then runs the detector on them.
- `--place` takes any area name in Bengaluru Urban (Koramangala, Whitefield, Electronic City,
  Anekal, Yelahanka …). Large areas are split into 0.05° tiles, within Mapillary's 0.01 deg²
  search limit.
- `review` shows each photo's boxes (open the file it names under
  `data/uploads/annotated/`) and asks which are right. That's the human feedback. Your answers
  become training labels; after 50 checked photos the detector retrains itself.
- `map` puts the hazards on the roads; `run_safest.py` then uses them.

**How many photos?** Start with 100–200 for one or two areas you know, so you can judge whether
the detections are right. Mapillary coverage in Bengaluru is best on main roads and patchy on side
streets. `mapillary-check` tells you how many photos exist in an area before you download.

## Licence and credit

Mapillary photos are **CC BY-SA 4.0**. Wherever you show them (report, slides, maps), credit
"Images © Mapillary contributors, CC BY-SA 4.0". Derived training data must keep the same licence.
