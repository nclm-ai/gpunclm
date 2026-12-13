"""Complete text-based Stage 1 curriculum: basic symbols and patterns.

This curriculum supplies authored learning documents for the existing NCLM
unified text Transformer. It does not create a separate model and it does not
claim pixel-level visual character recognition; image-based glyph recognition
requires a future neural vision pathway.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from pathlib import Path
import string
from typing import Any
import unicodedata


@dataclass(frozen=True)
class Stage1Unit:
    number: int
    unit_id: str
    title: str
    objective: str
    topics: tuple[str, ...]


STAGE1_UNITS: tuple[Stage1Unit, ...] = (
    Stage1Unit(1, "uppercase_alphabet", "Uppercase alphabet", "Recognize and order the 26 uppercase English letters.", ("A-Z", "letter names", "alphabet positions", "forward and reverse order")),
    Stage1Unit(2, "lowercase_and_case", "Lowercase alphabet and letter case", "Recognize lowercase letters and match uppercase/lowercase partners.", ("a-z", "case matching", "capital and small forms", "case conversion")),
    Stage1Unit(3, "letter_recognition", "Letter recognition and classification", "Distinguish letters, vowels, consonants, uppercase and lowercase forms.", ("vowels", "consonants", "letter identity", "look-alike pairs")),
    Stage1Unit(4, "digits_and_numbers", "Digits and basic numbers", "Recognize digits, number names, number order and simple counting sequences.", ("0-9", "zero to twenty", "tens", "digit order", "missing digits")),
    Stage1Unit(5, "math_and_common_symbols", "Mathematical and common symbols", "Identify common mathematical and keyboard symbols by their written form and name.", ("plus", "minus", "multiplication", "division", "equals", "comparison symbols", "percent")),
    Stage1Unit(6, "punctuation", "Punctuation", "Recognize common punctuation marks and associate each mark with its name and basic role.", ("period", "comma", "question mark", "exclamation mark", "colon", "semicolon", "quotes", "brackets", "hyphen")),
    Stage1Unit(7, "special_characters", "Special characters and whitespace", "Recognize common keyboard characters, separators and whitespace markers.", ("slash", "backslash", "underscore", "at sign", "hash", "braces", "brackets", "space", "tab", "line break")),
    Stage1Unit(8, "character_variations_unicode", "Character variations and selected Unicode", "Distinguish related but different characters, accented letters and selected Unicode symbols.", ("O/0/I/l/1", "ASCII and Unicode", "accented letters", "currency", "arrows", "code points")),
    Stage1Unit(9, "sequences_and_patterns", "Simple sequences and patterns", "Continue, reverse, complete and identify simple letter, digit and repeating patterns.", ("alphabet order", "counting", "skip patterns", "alternating patterns", "repetition", "missing item")),
    Stage1Unit(10, "mixed_character_understanding", "Mixed character understanding", "Read mixed strings and classify letters, digits, punctuation, whitespace and other symbols.", ("mixed strings", "character classes", "comparison", "difference detection", "simple parsing")),
)


@dataclass(frozen=True)
class Stage1Document:
    document_id: str
    unit: Stage1Unit
    split: str
    text: str
    example_count: int


@dataclass(frozen=True)
class Stage1EvalTask:
    task_id: str
    unit_id: str
    prompt: str
    options: tuple[str, ...]
    answer: str
    split: str


LETTERS = string.ascii_uppercase
LOWERCASE = string.ascii_lowercase
DIGITS = string.digits
VOWELS = "AEIOU"

NUMBER_NAMES = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty",
}

MATH_SYMBOLS = (
    ("+", "plus sign", "addition"), ("-", "minus sign", "subtraction"),
    ("*", "asterisk", "multiplication mark in some contexts"),
    ("×", "multiplication sign", "multiplication"),
    ("/", "slash", "division or a separator in different contexts"),
    ("÷", "division sign", "division"), ("=", "equals sign", "equality"),
    ("<", "less-than sign", "less than"), (">", "greater-than sign", "greater than"),
    ("%", "percent sign", "per hundred"), ("^", "caret", "exponent notation in some contexts"),
    ("±", "plus-minus sign", "plus or minus"), ("√", "square root sign", "square root"),
    ("≠", "not-equal sign", "not equal"), ("≤", "less-than-or-equal sign", "less than or equal"),
    ("≥", "greater-than-or-equal sign", "greater than or equal"),
)

PUNCTUATION = (
    (".", "period", "marks the end of a statement"),
    (",", "comma", "separates items or clauses"),
    ("?", "question mark", "marks a direct question"),
    ("!", "exclamation mark", "marks strong feeling or emphasis"),
    (":", "colon", "introduces an explanation or list"),
    (";", "semicolon", "can link closely related clauses"),
    ("'", "apostrophe", "appears in contractions and possession"),
    ('"', "quotation mark", "marks quoted words"),
    ("(", "left parenthesis", "opens a parenthetical part"),
    (")", "right parenthesis", "closes a parenthetical part"),
    ("[", "left square bracket", "opens a bracketed part"),
    ("]", "right square bracket", "closes a bracketed part"),
    ("{", "left curly brace", "opens a brace-delimited part"),
    ("}", "right curly brace", "closes a brace-delimited part"),
    ("-", "hyphen", "joins parts of some words"),
    ("—", "em dash", "marks a break in a sentence"),
    ("…", "ellipsis", "marks omitted or trailing words"),
    ("/", "slash", "separates alternatives or parts of a date"),
)

SPECIAL_CHARACTERS = (
    ("@", "at sign"), ("#", "number sign or hash"), ("$", "dollar sign"),
    ("&", "ampersand"), ("*", "asterisk"), ("_", "underscore"),
    ("\\", "backslash"), ("/", "forward slash"), ("|", "vertical bar or pipe"),
    ("~", "tilde"), ("`", "grave accent or backtick"), ("^", "caret"),
    ("=", "equals sign"), ("+", "plus sign"), ("<", "less-than sign"),
    (">", "greater-than sign"), ("{", "left curly brace"), ("}", "right curly brace"),
    ("[", "left square bracket"), ( "]", "right square bracket"),
    (" ", "space character"), ("\t", "tab character"), ("\n", "line-feed character"),
)

UNICODE_CHARACTERS = (
    ("é", "Latin small letter e with acute"),
    ("É", "Latin capital letter E with acute"),
    ("ñ", "Latin small letter n with tilde"),
    ("ü", "Latin small letter u with diaeresis"),
    ("ç", "Latin small letter c with cedilla"),
    ("ø", "Latin small letter o with stroke"),
    ("€", "euro sign"), ("£", "pound sign"), ("¥", "yen sign"),
    ("©", "copyright sign"), ("®", "registered sign"), ("™", "trade mark sign"),
    ("°", "degree sign"), ("§", "section sign"), ("¶", "pilcrow sign"),
    ("→", "rightwards arrow"), ("←", "leftwards arrow"),
    ("↑", "upwards arrow"), ("↓", "downwards arrow"), ("✓", "check mark"),
    ("Ω", "Greek capital letter omega"),
)

LOOKALIKE_PAIRS = (("O", "0"), ("I", "l"), ("l", "1"), ("B", "8"), ("S", "5"), ("Z", "2"), ("-", "—"))

# Keep sequence examples disjoint across splits so the held-out sequence probe
# tests pattern generalization rather than memorizing the same sequence rows.
SEQUENCE_TRAIN_ROWS = (
    ("A B C", "D", "alphabet-forward"),
    ("D E F", "G", "alphabet-forward"),
    ("J K L", "M", "alphabet-forward"),
    ("W X Y", "Z", "alphabet-forward"),
    ("Z Y X", "W", "alphabet-reverse"),
    ("0 1 2", "3", "digit-forward"),
    ("4 5 6", "7", "digit-forward"),
    ("7 8 9", "0", "digit-wrap"),
    ("A B A B", "A", "alternating"),
)
SEQUENCE_VALIDATION_ROWS = (
    ("F G H", "I", "alphabet-forward"),
    ("K L M", "N", "alphabet-forward"),
    ("Y X W", "V", "alphabet-reverse"),
    ("2 3 4", "5", "digit-forward"),
    ("M N M N", "M", "alternating"),
    ("3 4 3 4", "3", "alternating"),
    ("G I K", "M", "skip-letter"),
    ("5 7 9", "1", "skip-digit-wrap"),
    ("A B C A B", "C", "repeating-group"),
)
SEQUENCE_TEST_ROWS = (
    ("1 2 1 2", "1", "alternating"),
    ("X Y X Y", "X", "alternating"),
    ("A C E", "G", "skip-letter"),
    ("B D F", "H", "skip-letter"),
    ("1 3 5", "7", "skip-digit"),
    ("2 4 6", "8", "skip-digit"),
    ("C B A", "Z", "alphabet-reverse-wrap"),
    ("5 4 3", "2", "digit-reverse"),
    ("Q R Q R", "Q", "alternating"),
)


def _split_phrase(split: str) -> str:
    return {"train": "Lesson", "validation": "Review", "test": "Challenge"}[split]


def _qa_records_for_unit(unit_id: str, split: str) -> list[str]:
    """Add explicit short-answer practice in the same task format used by probes.

    Training sees a subset of values so skill probes still include held-out
    character/value combinations. Facts in the regular lesson text cover the
    full inventory.
    """
    rows: list[str] = []
    train_mode = split == "train"
    if unit_id == "uppercase_alphabet":
        letters = LETTERS[:13] if train_mode else LETTERS[13:]
        for letter in letters:
            following = chr(ord(letter) + 1)
            rows.append(f"Question: In alphabet order, what letter comes after {letter}? Answer: {following}.")
    elif unit_id == "lowercase_and_case":
        letters = LETTERS[:13] if train_mode else LETTERS[13:]
        for letter in letters:
            lower = letter.lower()
            rows.append(f"Question: What is the lowercase partner of uppercase {letter}? Answer: {lower}.")
            rows.append(f"Question: What is the uppercase partner of lowercase {lower}? Answer: {letter}.")
    elif unit_id == "letter_recognition":
        letters = LETTERS[:13] if train_mode else LETTERS[13:]
        for letter in letters:
            lower = letter.lower()
            rows.append(f"Question: What is the case code for {letter}? U means uppercase and L means lowercase. Answer: U.")
            rows.append(f"Question: What is the case code for {lower}? U means uppercase and L means lowercase. Answer: L.")
            vowel_code = "V" if letter in VOWELS else "C"
            rows.append(f"Question: Is {letter} a vowel or consonant? V means vowel and C means consonant. Answer: {vowel_code}.")
    elif unit_id == "digits_and_numbers":
        digits = "02468" if train_mode else "13579"
        for digit in digits:
            following = str((int(digit) + 1) % 10)
            rows.append(f"Question: Which digit comes after {digit} when counting from 0 to 9? Answer: {following}.")
            rows.append(f"Question: Which digit is represented by the number name {NUMBER_NAMES[int(digit)]}? Answer: {digit}.")
    elif unit_id == "math_and_common_symbols":
        selected = MATH_SYMBOLS[::2] if train_mode else MATH_SYMBOLS[1::2]
        for symbol, name, _meaning in selected:
            rows.append(f"Question: Which mathematical symbol is named {name}? Answer: {symbol}.")
    elif unit_id == "punctuation":
        selected = PUNCTUATION[::2] if train_mode else PUNCTUATION[1::2]
        for symbol, name, _role in selected:
            rows.append(f"Question: Which punctuation mark is called {name}? Answer: {symbol}.")
    elif unit_id == "special_characters":
        selected = SPECIAL_CHARACTERS[::2] if train_mode else SPECIAL_CHARACTERS[1::2]
        for symbol, name in selected:
            if symbol in {" ", "\t", "\n"}:
                continue
            rows.append(f"Question: Which keyboard character is named {name}? Answer: {symbol}.")
    elif unit_id == "character_variations_unicode":
        selected = UNICODE_CHARACTERS[::2] if train_mode else UNICODE_CHARACTERS[1::2]
        for char, name in selected:
            rows.append(f"Question: Which Unicode character is named {name}? Answer: {char}.")
    elif unit_id == "sequences_and_patterns":
        selected_rows = (
            SEQUENCE_TRAIN_ROWS if split == "train"
            else SEQUENCE_VALIDATION_ROWS if split == "validation"
            else SEQUENCE_TEST_ROWS
        )
        for sequence, answer, _pattern in selected_rows:
            rows.append(f"Question: Continue the pattern {sequence}. Next item: {answer}.")
    elif unit_id == "mixed_character_understanding":
        chars = [chr(value) for value in range(32, 127)]
        selected = chars[:48] if train_mode else chars[48:]
        code = {"uppercase letter": "U", "lowercase letter": "L", "digit": "D", "punctuation": "P", "whitespace": "W", "other symbol": "O"}
        for char in selected:
            shown = _display_char(char)
            kind = _ascii_kind(char)
            rows.append(
                f"Question: What type code describes {shown}? U=uppercase, L=lowercase, D=digit, P=punctuation, W=whitespace, O=other. Answer: {code[kind]}."
            )
    return rows


def _records_for_unit(unit_id: str, split: str) -> list[str]:
    unit_number = next(unit.number for unit in STAGE1_UNITS if unit.unit_id == unit_id)
    rng = random.Random(20261211 + unit_number * 101 + {"train": 1, "validation": 2, "test": 3}[split])
    records: list[str] = []
    phrase = _split_phrase(split)

    if unit_id == "uppercase_alphabet":
        order = list(LETTERS)
        if split != "train":
            rng.shuffle(order)
        for letter in order:
            lower = letter.lower()
            position = ord(letter) - ord("A") + 1
            if split == "train":
                records.append(f"Fact: {letter} is an uppercase English letter. Its alphabet position is {position}. Its lowercase partner is {lower}.")
            elif split == "validation":
                records.append(f"{phrase}: The capital letter at alphabet position {position} is {letter}. The matching small letter is {lower}.")
            else:
                records.append(f"{phrase}: Identify capital {letter}. It is letter number {position} and pairs with {lower}.")
        records.extend([
            "The English alphabet contains twenty-six letters.",
            "The first uppercase letter is A. The final uppercase letter is Z.",
            "Alphabet order moves from A toward Z. Reverse order moves from Z toward A.",
        ])

    elif unit_id == "lowercase_and_case":
        order = list(LOWERCASE)
        if split != "train":
            rng.shuffle(order)
        for lower in order:
            upper = lower.upper()
            if split == "train":
                records.append(f"Case pair: lowercase {lower} and uppercase {upper} are two written forms of the same letter.")
            elif split == "validation":
                records.append(f"{phrase}: The capital partner of small letter {lower} is {upper}.")
            else:
                records.append(f"{phrase}: Change lowercase {lower} to its uppercase form {upper}.")
        records.extend([
            "A capital letter is also called an uppercase letter.",
            "A small letter is also called a lowercase letter.",
            "Changing case changes the written form, not the letter's identity.",
        ])

    elif unit_id == "letter_recognition":
        order = list(LETTERS)
        if split != "train":
            rng.shuffle(order)
        for letter in order:
            kind = "vowel" if letter in VOWELS else "consonant"
            lower = letter.lower()
            if split == "train":
                records.append(f"Letter fact: {letter} is uppercase, {lower} is lowercase, and {letter} is a {kind}.")
            elif split == "validation":
                records.append(f"{phrase}: The letter {letter} belongs to the {kind} group. Its case is uppercase.")
            else:
                records.append(f"{phrase}: Classify {letter}: it is a {kind} and it is written in uppercase.")
        records.append("The five English vowel letters are A, E, I, O, and U. The other twenty-one letters are consonants.")
        for first, second in LOOKALIKE_PAIRS:
            records.append(f"Comparison: {first} and {second} are different characters, even when a typeface makes them look similar.")

    elif unit_id == "digits_and_numbers":
        values = list(range(21))
        if split != "train":
            rng.shuffle(values)
        for value in values:
            if split == "train":
                records.append(f"Number fact: {value} is written with the number name {NUMBER_NAMES[value]}.")
            elif split == "validation":
                records.append(f"{phrase}: The number name {NUMBER_NAMES[value]} represents {value}.")
            else:
                records.append(f"{phrase}: Read {value} as {NUMBER_NAMES[value]}.")
        for digit in DIGITS:
            nxt = str((int(digit) + 1) % 10)
            records.append(f"Digit sequence: after {digit} comes {nxt} when counting forward and wrapping after nine.")
        records.extend([
            "The ten single digits are 0, 1, 2, 3, 4, 5, 6, 7, 8, and 9.",
            "A number can contain one digit or several digits. The number 25 contains the digits 2 and 5.",
            "The tens from ten to one hundred include 10, 20, 30, 40, 50, 60, 70, 80, 90, and 100.",
        ])

    elif unit_id == "math_and_common_symbols":
        rows = list(MATH_SYMBOLS)
        if split != "train":
            rng.shuffle(rows)
        for symbol, name, meaning in rows:
            if split == "train":
                records.append(f"Symbol lesson: {symbol} is called the {name}. It can represent {meaning}.")
            elif split == "validation":
                records.append(f"{phrase}: The symbol named {name} is written {symbol}. Its common meaning is {meaning}.")
            else:
                records.append(f"{phrase}: Recognize {symbol}. Its name is {name}; its use includes {meaning}.")
        records.extend([
            "The equals sign is written =. It indicates that two expressions have the same value.",
            "The plus sign is written +. The minus sign is written -.",
            "A symbol can have different meanings in different contexts. Learn its name and its context.",
        ])

    elif unit_id == "punctuation":
        rows = list(PUNCTUATION)
        if split != "train":
            rng.shuffle(rows)
        for symbol, name, role in rows:
            if split == "train":
                records.append(f"Punctuation lesson: {symbol} is a {name}. It {role}.")
            elif split == "validation":
                records.append(f"{phrase}: The {name} is written {symbol}. {role.capitalize()}.")
            else:
                records.append(f"{phrase}: Identify the {name}: {symbol}. Its basic role is that it {role}.")
        records.extend([
            "A full stop and a period are two names for the punctuation mark .",
            "Punctuation helps readers understand the structure and tone of written text.",
            "A question mark ? is different from an exclamation mark !",
        ])

    elif unit_id == "special_characters":
        rows = list(SPECIAL_CHARACTERS)
        if split != "train":
            rng.shuffle(rows)
        for symbol, name in rows:
            shown = {" ": "[SPACE]", "\t": "[TAB]", "\n": "[LINE FEED]"}.get(symbol, symbol)
            if split == "train":
                records.append(f"Keyboard character lesson: {shown} represents the {name}.")
            elif split == "validation":
                records.append(f"{phrase}: The character {shown} is named {name}.")
            else:
                records.append(f"{phrase}: Recognize the {name}; its written marker is {shown}.")
        records.extend([
            "A space separates words. A tab is a spacing character. A line feed moves text to a new line.",
            "A forward slash / and a backslash \\ are different characters.",
            "Round parentheses ( ), square brackets [ ], and curly braces { } are different delimiter pairs.",
        ])

    elif unit_id == "character_variations_unicode":
        rows = list(UNICODE_CHARACTERS)
        if split != "train":
            rng.shuffle(rows)
        for char, name in rows:
            codepoint = f"U+{ord(char):04X}"
            normalized_name = unicodedata.name(char, name)
            if split == "train":
                records.append(f"Unicode lesson: {char} is {normalized_name}. Its code point is {codepoint}.")
            elif split == "validation":
                records.append(f"{phrase}: The character {char} has code point {codepoint} and Unicode name {normalized_name}.")
            else:
                records.append(f"{phrase}: Character {char} is identified by {codepoint}. Its name is {normalized_name}.")
        for first, second in LOOKALIKE_PAIRS:
            records.append(f"Character comparison: {first} is not the same character as {second}. Similar appearance does not make two code points identical.")
        records.extend([
            "ASCII includes the basic English letters, digits, punctuation and control codes.",
            "Unicode assigns code points to characters from many writing systems and symbol sets.",
            "A UTF-8 byte sequence can represent a Unicode character using one or more bytes.",
        ])

    elif unit_id == "sequences_and_patterns":
        sequences = list(
            SEQUENCE_TRAIN_ROWS if split == "train"
            else SEQUENCE_VALIDATION_ROWS if split == "validation"
            else SEQUENCE_TEST_ROWS
        )
        rng.shuffle(sequences)
        for sequence, expected, pattern in sequences:
            if split == "train":
                records.append(f"Pattern lesson ({pattern}): {sequence} __. The next item is {expected}.")
            elif split == "validation":
                records.append(f"{phrase}: Complete this {pattern} pattern: {sequence} __. Answer: {expected}.")
            else:
                records.append(f"{phrase}: Continue the {pattern} sequence {sequence}. The next item is {expected}.")
        records.extend([
            "A sequence is an ordered list of items.",
            "A repeating pattern uses the same group more than once.",
            "A missing-item task asks which item belongs in an empty position.",
            "A reverse alphabet sequence starts with Z and moves toward A.",
        ])

    elif unit_id == "mixed_character_understanding":
        chars = [chr(value) for value in range(33, 127)]
        if split == "train":
            selected = chars
        else:
            rng.shuffle(chars)
            selected = chars[:72]
        for char in selected:
            kind = _ascii_kind(char)
            display = _display_char(char)
            if split == "train":
                records.append(f"Mixed-character fact: {display} is classified as {kind}.")
            elif split == "validation":
                records.append(f"{phrase}: In a text string, {display} belongs to the {kind} character class.")
            else:
                records.append(f"{phrase}: Classify the character {display}. Its class is {kind}.")
        mixed_examples = ["A7?", "nclm_2026!", "Hi, 42.", "(B8)/C", "user@example.com", "x+y=9", "A_B-C", "go! 5?", "[a1]", "O0I1"]
        rng.shuffle(mixed_examples)
        for sample in mixed_examples:
            records.append(f"Mixed string: {sample}. It contains a combination of letters, digits, punctuation or symbols.")
        records.extend([
            "A text string can contain several different character classes.",
            "A character is one unit in a written sequence. A string is a sequence of characters.",
            "Spaces are characters too, even when they are not printed as visible marks.",
        ])

    else:
        raise ValueError(f"Unknown Stage 1 unit: {unit_id}")
    records.extend(_qa_records_for_unit(unit_id, split))
    return records


def _ascii_kind(char: str) -> str:
    if char.isspace():
        return "whitespace"
    if char.isalpha() and char.isascii():
        return "uppercase letter" if char.isupper() else "lowercase letter"
    if char.isdigit() and char.isascii():
        return "digit"
    if char in string.punctuation:
        return "punctuation"
    return "other symbol"


def _display_char(char: str) -> str:
    if char == " ":
        return "[SPACE]"
    if char == "\t":
        return "[TAB]"
    if char == "\n":
        return "[LINE FEED]"
    return repr(char)


def _build_documents() -> tuple[Stage1Document, ...]:
    documents: list[Stage1Document] = []
    for unit in STAGE1_UNITS:
        for split in ("train", "validation", "test"):
            records = _records_for_unit(unit.unit_id, split)
            header = (
                f"NCLM Stage 1 — Basic symbols and patterns.\n"
                f"Unit {unit.number}: {unit.title}.\n"
                f"Learning objective: {unit.objective}\n"
                "The following original examples teach written character identity and simple patterns.\n"
            )
            text = header + "\n".join(records) + "\n"
            document_id = f"nclm-stage1-{unit.unit_id}-{split}"
            documents.append(Stage1Document(document_id, unit, split, text, len(records)))
    return tuple(documents)


_STAGE1_DOCUMENTS = _build_documents()


def stage1_curriculum_summary() -> dict[str, Any]:
    """Describe the complete ten-unit Stage 1 scope and its honest limits."""
    split_counts = {"train": 0, "validation": 0, "test": 0}
    split_examples = {"train": 0, "validation": 0, "test": 0}
    unit_coverage: list[dict[str, Any]] = []
    total_bytes = 0
    for document in _STAGE1_DOCUMENTS:
        split_counts[document.split] += 1
        split_examples[document.split] += document.example_count
        total_bytes += len(document.text.encode("utf-8"))
    for unit in STAGE1_UNITS:
        docs = [item for item in _STAGE1_DOCUMENTS if item.unit.unit_id == unit.unit_id]
        unit_coverage.append({
            "unit": unit.number,
            "unit_id": unit.unit_id,
            "title": unit.title,
            "objective": unit.objective,
            "topics": list(unit.topics),
            "examples_by_split": {
                split: next(item.example_count for item in docs if item.split == split)
                for split in ("train", "validation", "test")
            },
        })
    return {
        "curriculum_id": "nclm_stage1_basic_symbols_v0_7",
        "title": "NCLM Stage 1 — Basic symbols and patterns",
        "unit_count": len(STAGE1_UNITS),
        "document_count": len(_STAGE1_DOCUMENTS),
        "documents_by_split": split_counts,
        "examples_by_split": split_examples,
        "total_utf8_bytes": total_bytes,
        "units": unit_coverage,
        "core_coverage": {
            "uppercase_letters": 26,
            "lowercase_letters": 26,
            "digits": 10,
            "punctuation_marks": len(PUNCTUATION),
            "math_and_common_symbols": len(MATH_SYMBOLS),
            "special_characters_including_whitespace": len(SPECIAL_CHARACTERS),
            "selected_unicode_characters": len(UNICODE_CHARACTERS),
            "look_alike_pairs": len(LOOKALIKE_PAIRS),
            "ascii_printable_range": "U+0020 through U+007E",
        },
        "learning_objective": "Recognize text-encoded characters, classify common character types, compare forms, and complete simple sequences.",
        "limitations": [
            "The active model is text-only. This stage teaches characters represented as text, not pixel-level recognition from images or different font renderings.",
            "Selected Unicode examples are included; this is not exhaustive Unicode coverage.",
            "Character names and symbol meanings are introductory and can vary by context.",
            "The corpus is original starter material, not a large-scale or independently reviewed language dataset.",
            "Passing next-token loss evaluation does not prove character mastery; use the separate Stage 1 skill evaluation and inspect its per-unit scores.",
        ],
    }


def build_stage1_foundation(output_dir: str | Path) -> dict[str, Any]:
    """Write the Stage 1 ten-unit corpus with provenance-safe splits."""
    destination = Path(output_dir).expanduser()
    manifest_rows: list[dict[str, Any]] = []
    bytes_written = 0
    for document in _STAGE1_DOCUMENTS:
        relative = Path("texts") / document.split / f"{document.document_id}.txt"
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = document.text.encode("utf-8")
        target.write_bytes(encoded)
        bytes_written += len(encoded)
        manifest_rows.append({
            "document_id": document.document_id,
            "text_file": relative.as_posix(),
            "split": document.split,
            "source_group": f"nclm-stage1-{document.unit.unit_id}-{document.split}",
            "source": "NCLM original Stage 1 basic symbols and patterns curriculum",
            "license": "MIT",
            "permission_basis": "original project-authored curriculum material",
            "curriculum_stage": 1,
            "curriculum_stage_title": "Basic symbols and patterns",
            "lesson_id": document.unit.unit_id,
            "lesson_title": document.unit.title,
            "learning_objective": document.unit.objective,
            "example_count": document.example_count,
        })
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest_rows),
        encoding="utf-8",
        newline="\n",
    )
    summary = stage1_curriculum_summary()
    summary["manifest"] = "manifest.jsonl"
    summary["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    summary_path = destination / "curriculum.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary["output_dir"] = str(destination.resolve())
    summary["manifest_path"] = str(manifest_path.resolve())
    summary["bytes_written"] = bytes_written
    return summary


def _task(task_id: str, unit_id: str, prompt: str, options: tuple[str, ...], answer: str, split: str) -> Stage1EvalTask:
    if len(options) < 2 or answer not in options:
        raise ValueError(f"Invalid options for Stage 1 evaluation task {task_id}")
    if len(set(options)) != len(options):
        raise ValueError(f"Duplicate options in Stage 1 evaluation task {task_id}")
    return Stage1EvalTask(task_id, unit_id, prompt, options, answer, split)


def build_stage1_evaluation_tasks(split: str = "test") -> tuple[Stage1EvalTask, ...]:
    """Create independent choice-scoring checks; all answers are short continuations."""
    if split not in {"validation", "test"}:
        raise ValueError("Stage 1 evaluation split must be validation or test")
    tasks: list[Stage1EvalTask] = []
    letter_options = tuple(LETTERS)
    lower_options = tuple(LOWERCASE)
    digit_options = tuple(DIGITS)

    for letter in LETTERS[:-1]:
        expected = chr(ord(letter) + 1)
        prompt = f"Question: In alphabet order, what letter comes after {letter}? Answer: "
        tasks.append(_task(f"u1-next-{letter}", "uppercase_alphabet", prompt, letter_options, expected, split))

    for letter in LETTERS:
        lower = letter.lower()
        p1 = f"Question: What is the lowercase partner of uppercase {letter}? Answer: "
        p2 = f"Question: What is the uppercase partner of lowercase {lower}? Answer: "
        tasks.append(_task(f"u2-lower-{letter}", "lowercase_and_case", p1, lower_options, lower, split))
        tasks.append(_task(f"u2-upper-{letter}", "lowercase_and_case", p2, letter_options, letter, split))

    for letter in LETTERS:
        lower = letter.lower()
        case_prompt = f"Question: What is the case code for {letter}? U means uppercase and L means lowercase. Answer: "
        case_options = ("U", "L")
        tasks.append(_task(f"u3-case-upper-{letter}", "letter_recognition", case_prompt, case_options, "U", split))
        lower_prompt = f"Question: What is the case code for {lower}? U means uppercase and L means lowercase. Answer: "
        tasks.append(_task(f"u3-case-lower-{letter}", "letter_recognition", lower_prompt, case_options, "L", split))
        vowel_prompt = f"Question: Is {letter} a vowel or consonant? V means vowel and C means consonant. Answer: "
        tasks.append(_task(f"u3-vowel-{letter}", "letter_recognition", vowel_prompt, ("V", "C"), "V" if letter in VOWELS else "C", split))

    for digit in DIGITS:
        next_digit = str((int(digit) + 1) % 10)
        prompt = f"Question: Which digit comes after {digit} when counting from 0 to 9? Answer: "
        tasks.append(_task(f"u4-next-{digit}", "digits_and_numbers", prompt, digit_options, next_digit, split))
        word = NUMBER_NAMES[int(digit)]
        word_prompt = f"Question: Which digit is represented by the number name {word}? Answer: "
        tasks.append(_task(f"u4-name-{digit}", "digits_and_numbers", word_prompt, digit_options, digit, split))

    for symbol, name, _meaning in MATH_SYMBOLS:
        math_options = tuple(dict.fromkeys(
            item[0] for item in MATH_SYMBOLS
            if len(item[0].encode("utf-8")) == len(symbol.encode("utf-8"))
        ))
        prompt = f"Question: Which mathematical symbol is named {name}? Answer: "
        tasks.append(_task(f"u5-symbol-{ord(symbol):x}", "math_and_common_symbols", prompt, math_options, symbol, split))

    for symbol, name, _role in PUNCTUATION:
        punctuation_options = tuple(dict.fromkeys(
            item[0] for item in PUNCTUATION
            if len(item[0].encode("utf-8")) == len(symbol.encode("utf-8"))
        ))
        prompt = f"Question: Which punctuation mark is called {name}? Answer: "
        tasks.append(_task(f"u6-punctuation-{ord(symbol):x}", "punctuation", prompt, punctuation_options, symbol, split))

    special_options = tuple(dict.fromkeys(item[0] for item in SPECIAL_CHARACTERS if item[0] not in {" ", "\t", "\n"}))
    for symbol, name in SPECIAL_CHARACTERS:
        if symbol in {" ", "\t", "\n"}:
            continue
        prompt = f"Question: Which keyboard character is named {name}? Answer: "
        tasks.append(_task(f"u7-special-{ord(symbol):x}", "special_characters", prompt, special_options, symbol, split))

    accent_options = tuple(item[0] for item in UNICODE_CHARACTERS if len(item[0].encode("utf-8")) == 2)
    arrow_options = ("→", "←", "↑", "↓")
    for char, name in UNICODE_CHARACTERS:
        options = arrow_options if char in arrow_options else accent_options if char in accent_options else tuple(item[0] for item in UNICODE_CHARACTERS if len(item[0].encode("utf-8")) == len(char.encode("utf-8")))
        prompt = f"Question: Which Unicode character is named {name}? Answer: "
        tasks.append(_task(f"u8-unicode-{ord(char):x}", "character_variations_unicode", prompt, tuple(options), char, split))

    pattern_rows = (
        SEQUENCE_VALIDATION_ROWS if split == "validation" else SEQUENCE_TEST_ROWS
    )
    for index, (sequence, answer, _pattern) in enumerate(pattern_rows):
        options = digit_options if any(char.isdigit() for char in sequence) else letter_options
        if "alternating" in _pattern:
            options = tuple(sorted(set(sequence.split())))
        prompt = f"Question: Continue the pattern {sequence}. Next item: "
        tasks.append(_task(f"u9-pattern-{index:02d}", "sequences_and_patterns", prompt, tuple(options), answer, split))

    categories = ("U", "L", "D", "P", "W", "O")
    sample_chars = [chr(value) for value in range(32, 127)]
    if split == "validation":
        sample_chars = sample_chars[::2]
    for char in sample_chars:
        kind = _ascii_kind(char)
        answer = {"uppercase letter": "U", "lowercase letter": "L", "digit": "D", "punctuation": "P", "other symbol": "O", "whitespace": "W"}[kind]
        shown = _display_char(char)
        prompt = f"Question: What type code describes {shown}? U=uppercase, L=lowercase, D=digit, P=punctuation, W=whitespace, O=other. Answer: "
        tasks.append(_task(f"u10-type-{ord(char):02x}", "mixed_character_understanding", prompt, categories, answer, split))

    # Validation probes use the training-side answer-practice values; test probes
    # use complementary values not present in that short-answer subset. The
    # underlying character facts may still appear in regular lesson text.
    def belongs_to_training_side(task: Stage1EvalTask) -> bool:
        task_id = task.task_id
        if task.unit_id == "uppercase_alphabet":
            return task_id[-1] <= "M"
        if task.unit_id == "lowercase_and_case":
            return task_id[-1].upper() <= "M"
        if task.unit_id == "letter_recognition":
            return task_id[-1].upper() <= "M"
        if task.unit_id == "digits_and_numbers":
            return int(task_id[-1]) % 2 == 0
        if task.unit_id == "math_and_common_symbols":
            symbol = chr(int(task_id.rsplit("-", 1)[1], 16))
            return next(index for index, row in enumerate(MATH_SYMBOLS) if row[0] == symbol) % 2 == 0
        if task.unit_id == "punctuation":
            symbol = chr(int(task_id.rsplit("-", 1)[1], 16))
            return next(index for index, row in enumerate(PUNCTUATION) if row[0] == symbol) % 2 == 0
        if task.unit_id == "special_characters":
            symbol = chr(int(task_id.rsplit("-", 1)[1], 16))
            return next(index for index, row in enumerate(SPECIAL_CHARACTERS) if row[0] == symbol) % 2 == 0
        if task.unit_id == "character_variations_unicode":
            char = chr(int(task_id.rsplit("-", 1)[1], 16))
            return next(index for index, row in enumerate(UNICODE_CHARACTERS) if row[0] == char) % 2 == 0
        if task.unit_id == "sequences_and_patterns":
            # Sequence tasks were created from split-specific pattern sets above.
            return split == "validation"
        if task.unit_id == "mixed_character_understanding":
            return int(task_id.rsplit("-", 1)[1], 16) < 80
        return False

    return tuple(
        task for task in tasks
        if belongs_to_training_side(task) == (split == "validation")
    )


__all__ = [
    "Stage1EvalTask", "Stage1Unit", "STAGE1_UNITS", "build_stage1_evaluation_tasks",
    "build_stage1_foundation", "stage1_curriculum_summary",
]
