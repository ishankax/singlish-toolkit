# singlish-toolkit

Small, dependency-free tools for **Singlish**: Sinhala typed in English letters, often mixed with English.
The same word gets many spellings (`kawada`, `kewada`, `kwd`), which breaks search and language detection.

```bash
pip install singlish-toolkit
```

```python
from singlish import LangID, normalize, romanize

romanize("මොකද")                    # 'mokada'
normalize("kewada")["key"]          # 'kavada', same as "kawada"
normalize("kwd")["skeleton"]        # 'kvd', same as "kawada"
LangID().tag_sequence("machan meeting eka heta 5 ta".split())
# ['si-latin', 'en', 'si-latin', 'si-latin', 'num', 'si-latin']
```

| Module | Does |
|---|---|
| `romanize` | Sinhala script to Latin letters |
| `normalize` | A search key and a vowel-free skeleton. The raw text is never changed |
| `langid` | Tags each word: `si-latin`, `en`, `si-script`, `num`, `emoji`, `other` |

## Limits

- The keys are loose on purpose and are for search, not for correcting text.
- The language tagger is seeded from small hand-made word lists. Its accuracy on real chat has not been measured.
- Early project: the API may change.

## Test

```bash
python3 -m unittest
```

MIT licence.
