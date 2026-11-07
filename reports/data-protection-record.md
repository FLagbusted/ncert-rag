# What this box stores

One page about the textbook question-answering box in this school. Written for a parent, a
head teacher or an inspector who asks what is on it. Fill in the three blanks marked
**[school]** before handing it to anyone.

- **Where the box stands:** **[school]**
- **Who holds its admin secret:** **[school]**
- **Who to ask about this page:** **[school]**

## What it is

A single computer, kept in the school, holding the NCERT textbooks for classes 9–12. A
teacher types a question on the staffroom network and it answers with the book, chapter and
printed page. It has **no internet connection**, sends nothing out of the building, and uses
no outside service.

## What it stores

| What | Where | Holds |
|---|---|---|
| The textbooks | `sources/` | Official NCERT chapter PDFs. `LICENCE_BASIS.yaml` records the school's basis for holding each one. |
| The searchable text | `extracted/`, `chunks/`, `index/` | The books' own words, cut into passages, plus the numbers that make them searchable. |
| Figure list | `figures/` | For each diagram: the page, the rectangle on it, the caption. **No pictures are stored** — a diagram is cut out of the PDF when a teacher asks for it. |
| Book provenance | `logs/provenance.jsonl` | File name, checksum, licence basis, date added. |
| Unanswered questions | `logs/abstentions.jsonl` | The question text, class, subject, medium, time — written when the books could not answer, so a head teacher can see what the shelf is missing. |
| Reported answers | `logs/flagged.jsonl` | The question, the answer and the citations, plus a teacher's note, written only when a teacher presses "report this answer". |
| The admin door | `auth/admin.json`, `auth/keys.json` | One scrypt hash of the box's single admin secret, and a failure count. Readable only by the account that runs the box. |
| Admin activity | `logs/admin-audit.log` | That someone signed in to the admin page, or failed to, and what they cleared. Never the secret or the session token. |
| Worksheets and papers | `outputs/` | Generated worksheets, answer keys, and filed copies of the two logs above. |

## What it does not store

- **No teacher or pupil accounts.** Teachers do not sign in. There is no name, no email
  address, no password and no user list anywhere on the box.
- **No pupil records of any kind** — no names, marks, attendance or progress.
- **No question history belonging to a person.** A teacher's questions are not kept, except
  the two cases in the table above, and neither says who asked.
- **No tracking.** No analytics, no advertising, no third-party code on the page. The
  worksheet a teacher is building is held in that teacher's own browser, not on the box.

## Three things to be honest about

1. **Free text is the one way personal data could get in.** The question a teacher types,
   and the note on a reported answer, are stored as typed. If a teacher writes a pupil's
   name into a question, that name is now in a log. Tell staff not to, and clear the logs
   from the admin page when they have been read. Both logs stop growing at a fixed size.
2. **The box's console output names the devices that connect to it.** While it is running it
   prints one line per request, including the network address of the laptop that asked. The
   program never writes that to a file, but whoever starts the box can redirect it into one.
   Don't, or keep it short-lived.
3. **The admin page over plain network traffic is a weak door.** Anyone on the same school
   network can read it, and the secret with it. It is off by default. If it is turned on, it
   should sit behind a private network (Tailscale) or a local certificate first.

## If the box is lost or stolen

The books on it are public. The only sensitive thing it holds is the hash of its own admin
secret, which cannot be read back into a usable secret. The two logs may hold question text,
so they are the thing to think about — see point 1 above. Run `./rag admin-secret --tenant
<tenant> --rotate` on any replacement box so the old secret opens nothing.

## Our reading of the law, which a school should confirm locally

This box is built to hold **no personal data**, which is why it has no sign-in: under the
Digital Personal Data Protection Act 2023, a system that processes no personal data does not
engage s.3, and so does not bring with it the consent-notice, breach-notification and
retention duties that follow. That is the reason there is one secret for the whole box
rather than an account for each teacher — a list of teachers would itself be personal data,
and would put the box back inside the Act.

This is the project's own assessment, not legal advice, and the two honest caveats above are
exactly where it could stop being true in a particular school. A school that wants to rely
on it should have someone local check it against how the box is actually used.

Longer reasoning, parameters and the threat model: `reports/Offline school server auth
design.md` and `docs/DECISIONS.md` (changes 37, 56, 57).
