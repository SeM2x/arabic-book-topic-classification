# Corpus spot-check (16 December 2026)

A manual/scripted spot-check was performed after extraction and validation.

- 61/61 metadata rows have `extraction_status = ok`; 0 conflicts, 0 duplicates, 0 failed extractions.
- No HTML tags (`<html`, `<div`), `&nbsp;`, `safahat.org`, `hindawi.org`, "تحميل الكتاب" or "جميع حقوق النشر" were found in any cleaned text.
- The substring "هذه النسخة" occurs in 7 books only as ordinary narrative/legal prose inside chapters, not as the Hindawi copyright page (the copyright/nav/cover documents are skipped by `extract_epub`).
- The substring "Page " in two business books occurs inside bibliographic references (e.g. English citations), not as repeated page furniture.
- Random books inspected at start/end (3 per category):
  - Politics `93795181` (الاستغراب: موجز تاريخ النزعة المعادية للغرب), `81747025` (ثقافة النظام العشوائي), `27197141` (الأخلاق والسياسة): body starts with title/introduction; end contains normal footnotes/bibliography.
  - Business `95393170` (الجمهور: التسويق في عالم رقمي), `90759075` (العمل الجماعي من أجل الابتكار), `26269696` (الاجتماعات القاتلة): body starts with dedication/foreword; end contains normal references or conclusion.
- The corpus retains diacritics and natural orthography; NLP normalisation is done later in `src/preprocessing.py` and never overwrites the corpus files.
