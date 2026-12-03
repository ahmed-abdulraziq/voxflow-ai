"""Pronunciation fixes applied after CATT diacritization (standard library only).

CATT gets common words wrong in a way that changes how SILMA says them, and
Whisper cannot hear the difference, so the listen-back check never catches it.
The worst case in course videos is the imperative: "انتقل إلى..." comes out as
the past tense انْتَقَلَ ("he moved") instead of انْتَقِلْ ("go").

Two sources of fixes:
  * pronunciation/ar.txt - an editable word list, with two sections:
      [always]   words that are always pronounced this way;
      [command]  imperatives, applied only where a command is expected: at the
                 start of a sentence or clause, after ثم, or with و/ف attached.
  * the course glossary - any Arabic word written there with tashkeel
    (e.g. `sender = المُرسِل`) is pronounced as written.

Merging rule, letter by letter: a letter the entry marks takes the entry's
marks; a letter the entry leaves bare keeps CATT's marks. So an entry can fix
one letter (المُرسِل) or a whole word (انْتَقِلْ), and leaving the last letter
bare (الدِّرَاسِيَّة) keeps CATT's case ending.
"""
from __future__ import annotations

import re
from pathlib import Path

LETTERS = "ء-غف-يٱ"
MARKS = "ً-ْٰ"
SHADDA = "ّ"
SUKUN = "ْ"
KASRA = "ِ"
WORD = re.compile(f"[{LETTERS}][{LETTERS}{MARKS}ـ]*")
MARK = re.compile(f"[{MARKS}]")
CLAUSE_BREAK = re.compile(r"[.!?؟،,;؛:\"«»()\[\]\-–—\n]")
PROCLITICS = {"و": "َ", "ف": "َ", "ب": KASRA, "ل": KASRA, "ك": "َ"}
KEY_NORMALIZE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})

Units = list[list[str]]  # [[letter, marks], ...]


def units(word: str) -> Units:
    out: Units = []
    for ch in word.replace("ـ", ""):
        if MARK.match(ch):
            if out:
                out[-1][1] += ch
        else:
            out.append([ch, ""])
    return out


def key(word: str) -> str:
    return "".join(u[0] for u in units(word)).translate(KEY_NORMALIZE)


def has_marks(word: str) -> bool:
    return bool(MARK.search(word))


def merge(entry: Units, catt: Units) -> Units:
    """Letters come from the entry (it may fix a hamza, e.g. ادخل -> أدخل).
    A bare entry letter keeps CATT's marks. A marked one decides the shadda
    (present or not); its vowel wins too, but if it gives only a shadda, CATT's
    vowel stays (الدِّرَاسِيّ + CATT's case ending)."""
    out = []
    for (e, em), (_, cm) in zip(entry, catt):
        if not em:
            out.append([e, cm])
            continue
        vowel = em.replace(SHADDA, "") or cm.replace(SHADDA, "")
        out.append([e, (SHADDA if SHADDA in em else "") + vowel])
    return out


def join(us: Units) -> str:
    return "".join(l + m for l, m in us)


def canonical(word: str) -> str:
    """Same marks in a fixed order (CATT writes shadda before or after the vowel)."""
    return "".join(l + "".join(sorted(m)) for l, m in units(word))


FUTURE_SIN = re.compile(f"^س{SUKUN}(?=[تينأ])")
DAMMA, FATHA = "ُ", "َ"
DEFINITE = re.compile(r"^[وفبك]?ال|^لل")


def masculine_you(us: Units) -> bool:
    """Word-final كِ (feminine "you/your") -> كَ, so the learner is addressed one
    way throughout (CATT mixes يُمْكِنُكَ with اهْتِمَامِكِ in one video).
    Skipped for words with ال, which cannot carry the pronoun (الْمُشْتَرَكِ)."""
    if len(us) < 2 or us[-1][0] != "ك" or KASRA not in us[-1][1] or us[-2][0] == "ا":
        return False
    if DEFINITE.match("".join(u[0] for u in us)):
        return False
    us[-1][1] = us[-1][1].replace(KASRA, FATHA)
    return True


def accusative(us: Units) -> bool:
    """The object right after a transitive command (اسْتَخْدِمْ مُرَشِّحُ): CATT
    often gives it a damma. Fatha, or kasra for the -ات plural."""
    if not us or DAMMA not in us[-1][1]:
        return False
    plural = len(us) > 2 and us[-2][0] == "ا" and us[-1][0] == "ت"
    us[-1][1] = us[-1][1].replace(DAMMA, KASRA if plural else FATHA)
    return True


class Lexicon:
    def __init__(self) -> None:
        self.always: dict[str, Units] = {}
        self.command: dict[str, Units] = {}
        self.transitive: set[str] = set()  # commands that take a direct object

    def __len__(self) -> int:
        return len(self.always) + len(self.command)

    def add(self, word: str, section: str = "always") -> None:
        word = word.strip()
        if word.endswith("+") and section == "command":
            word = word[:-1]
            self.transitive.add(key(word))
        if not WORD.fullmatch(word) or not has_marks(word):
            return
        (self.command if section == "command" else self.always)[key(word)] = units(word)

    def load_file(self, path: Path) -> "Lexicon":
        section = "always"
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r"\[(\w+)\]", line)
            if m:
                section = m.group(1).lower()
                continue
            for w in line.split():
                self.add(w, section)
        return self

    def load_glossary(self, path: Path) -> "Lexicon":
        """Diacritized Arabic words on the target side of `source = target` lines."""
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                for w in WORD.findall(line.split("=", 1)[1]):
                    if has_marks(w):
                        self.add(w, "always")
        return self

    def _match(self, word: str, table: dict[str, Units]) -> Units | None:
        """Look the word up as is, then with a one-letter proclitic (و ف ب ل ك)."""
        us = units(word)
        k = key(word)
        if k in table and len(table[k]) == len(us):
            return merge(table[k], us)
        if len(us) > 2 and us[0][0] in PROCLITICS:
            rest = table.get(k[1:])
            if rest and len(rest) == len(us) - 1:
                return [[us[0][0], PROCLITICS[us[0][0]]]] + merge(rest, us[1:])
            # لِ + الـ is written لل (للمرسل = لِ + المرسل): the alif is dropped.
            rest = table.get("ا" + k[1:]) if us[0][0] == "ل" and us[1][0] == "ل" else None
            if rest and len(rest) == len(us):
                return [["ل", KASRA]] + merge(rest[1:], us[1:])
        return None

    def apply(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Return the fixed text and the (before, after) words that changed."""
        if not len(self):
            return text, []
        parts = WORD.split(text)
        words = WORD.findall(text)
        changes = []
        object_next = False
        for i, w in enumerate(words):
            after_command, object_next = object_next and not parts[i].strip(), False
            new = self._match(w, self.always)
            if new is None and self.command:
                clause_start = i == 0 or bool(CLAUSE_BREAK.search(parts[i])) or key(words[i - 1]) == "ثم"
                proclitic = units(w)[0][0] in ("و", "ف")
                if clause_start or proclitic:
                    new = self._match(w, self.command)
                    stem = key(w)[1:] if proclitic and key(w) not in self.command else key(w)
                    object_next = new is not None and stem in self.transitive
                    # Hamzat al-wasl next (اخترْ + الملف): the final sukun becomes a kasra.
                    if new and new[-1][1].endswith(SUKUN) and i + 1 < len(words) \
                            and "".join(u[0] for u in units(words[i + 1])[:2]) == "ال" \
                            and not parts[i + 1].strip():  # raw letters: إلى is not ال
                        new[-1][1] = new[-1][1].replace(SUKUN, KASRA)
            us = new if new is not None else units(w)
            if after_command:
                accusative(us)
            masculine_you(us)
            fixed = join(us)
            # No Arabic word starts with a sukun; CATT puts one on the future
            # prefix (سْتُصْبِحْ), which is always سَ.
            fixed = FUTURE_SIN.sub("سَ", fixed)
            if canonical(fixed) != canonical(w):
                changes.append((w, fixed))
                words[i] = fixed
        out = [parts[0]]
        for w, p in zip(words, parts[1:]):
            out += [w, p]
        return "".join(out), changes


def load(lexicon_file: Path | None, glossary: Path | None = None) -> Lexicon:
    lex = Lexicon()
    if lexicon_file and lexicon_file.exists():
        lex.load_file(lexicon_file)
    if glossary and glossary.exists():
        lex.load_glossary(glossary)
    return lex
