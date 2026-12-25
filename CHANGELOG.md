# Changelog

## Unreleased

### Fixed

- Source documents that share a filename stem (for example `deck.pdf` and
  `deck.docx`) no longer overwrite each other's Markdown export. New exports keep
  the source extension (`deck.pdf.<hash>.md`). Existing exports are not renamed.
- Source documents in different folders that mirror to the same export folder no
  longer overwrite each other: export names include a hash of the source path.
- Very long source filenames are shortened in the export name instead of failing
  with a filesystem error.
- The investment memo is now written to
  `<export root>/<company>/<data-room id>/investment_memo.md`, so data rooms with
  the same folder name no longer overwrite each other's memo. The location no
  longer depends on the folder the script is run from. Existing memos are not
  moved. A source document with that name no longer skips the path hash.
