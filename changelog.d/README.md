# Changelog fragments

Each PR a user can notice adds one file here instead of editing `CHANGELOG.md`.
New files never conflict with each other. The release PR turns them into the
dated section of `CHANGELOG.md` with `make changelog`, which deletes them.

## Name

`+<branch>.<type>.md`, for example `+fix-vertex-quota.fixed.md`. The `+` says
the name carries no issue number; put the issue in the text. `<type>` is one of
the six of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/):

| Type | For |
|---|---|
| `added` | A new feature, provider, option or model type |
| `changed` | Existing behaviour that changes, documentation users notice included |
| `deprecated` | Something that still works but will be removed |
| `removed` | Something that no longer exists |
| `fixed` | A bug fix |
| `security` | A vulnerability fix |

Two changes of different types in one PR: two files, `+<branch>.added.md` and
`+<branch>.fixed.md`. Two of the same type: `+<branch>-2.fixed.md`.

## Text

The bullet's text, without the leading `- ` and without indentation. Wrap at
about 80 columns and end with the issue number. One or two sentences on what
changes for the user and what they must do. Start with **Breaking** only when
working code has to change:

```markdown
**Breaking:** `AIFactory.create_language()` raises `ValueError` when the model
is missing, instead of choosing one. Pass `model_name`. (#123)
```

A fragment is always one bullet. Text that introduces a whole section has no
place here; the release PR can add it by hand.

## Order

Within a type, towncrier sorts the entries by their text: **Breaking** first,
then capitals, then `` `code` ``, then lower case. Only the release PR may
reorder them by hand.

## Check and preview

```bash
uv run --only-group changelog towncrier check --compare-with origin/main
make changelog-draft    # the next section, without touching any file
```

CI fails a PR that has no fragment, or that edits `CHANGELOG.md` outside a
release. A maintainer applies the `skip-changelog` label to a PR users will not
notice, or to one that corrects an old entry.
