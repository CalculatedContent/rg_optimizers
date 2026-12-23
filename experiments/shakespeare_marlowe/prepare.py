"""Build a held-out Marlowe corpus for a Tiny Shakespeare next-character LM.

Usage: python prepare.py [output_directory]. No third-party libraries needed.
Inputs are five complete public-domain dramatic texts, in their GITenberg
transcriptions. We extract dialogue, omitting editorial matter and stage directions.
"""
from pathlib import Path
import hashlib
import itertools
import json
import re
import sys
import time
import urllib.request

# Split, GITenberg project, commit, source SHA256, first and last lines (inclusive),
# number of spaces preceding spoken text in this edition.
PLAYS = [
    ("train", "Tamburlaine-the-Great---Part-1_1094", "56980661cf989b07a6f702213da31631131a9d39",
     "bd93d6fef24baf176f01899885ef42f6d58533d9ba42486b472f36a86a66b999", 244, 3265, 5),
    ("train", "Tamburlaine-the-Great---Part-2_1589", "b8b881c03b6988fda829f1a80f7c6487e03b684c",
     "853dd2ded8d98c650d86a80286766b7569f451fae665a4d6d465f63847e330b2", 132, 3113, 5),
    ("train", "The-Jew-of-Malta_901", "ed9b48fefd20d7ec103fbb98c08793b0310d98d3",
     "840bb4971d949b0ee68ccb132782c9d641bc5ba47d86e05d4618807c86bc249d", 174, 3782, 5),
    ("val", "Massacre-at-Paris_1496", "f370f904ce757eea874144620849cc0efa01e8aa",
     "48ddf3d5eee6ab9dad38327912aa0ac5f34e444bbc587ec403c7e5236c50a511", 159, 2291, 3),
    ("test", "The-Tragical-History-of-Doctor-Faustus--13-From-the-Quarto-of-1616_811",
     "9bbeac713ecaf25796743e895205fa4463df6977",
     "7d0056a4f1e63a7db6147a75811400348a4e4a6c3f3f0ecbd72e76f02a8c16c2", 142, 2994, 5),
]
ALPHABET = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def sha(s):
    return hashlib.sha256(s).hexdigest()


def read_source(path, url, digest):
    if path.exists() and sha(path.read_bytes()) == digest:
        return path.read_bytes()
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                source = response.read()
            if sha(source) != digest:
                raise ValueError(f"Source checksum mismatch for {url}")
            path.write_bytes(source)
            return source
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)


def clean(source, start, end, indent):
    rows = source.decode("latin-1").splitlines()[start-1:end]
    s = "\n".join(row.strip() for row in rows if len(row)-len(row.lstrip()) == indent)
    s = s.replace("]From", "From").replace("0, what a cozening", "O, what a cozening")
    s = re.sub(r" ?\[\d+\]", "", s)
    # Keep short editorial completions in the spoken dialogue.
    s = re.sub(r"\[(s|e|task|of|any|and|thee|reveal|s'|'s|he|'ll|to atone|force from me|to a|[;?.])\]", r"\1", s)
    s = re.sub(r" ?\[[^\]]*\]", "", s)
    s = s.translate(str.maketrans({"(": "", ")": "", '"': "'"}))
    clean_lines = []
    ordinal = {"1": "FIRST", "2": "SECOND", "3": "THIRD", "31": "THIRD"}
    for row in s.splitlines():
        line = " ".join(row.split())
        if not line:
            continue
        line = re.sub(r"^(\d+)(?=\.| MURD\.)", lambda m: ordinal[m[1]], line)
        line = re.sub(r"^([A-Z][A-Z &'-]{1,35})\. *(.*)$", r"\n\1:\n\2", line).rstrip()
        clean_lines.append(line)
    text = "\n".join(clean_lines).strip()+"\n"
    if set(text)-set(ALPHABET):
        raise ValueError(f"Unexpected characters {set(text)-set(ALPHABET)}")
    return text


def ngrams(text):
    # Compare every overlapping 64-character context, ignoring case,
    # punctuation and layout, rather than only chunk boundaries.
    normalized = re.sub("[^a-z]", "", text.lower())
    return {normalized[i:i+64] for i in range(len(normalized)-63)}


def main(dest):
    cache = dest/"original"
    cache.mkdir(parents=True, exist_ok=True)
    outputs = {"train": [], "val": [], "test": []}
    manifest = {"author": "Christopher Marlowe", "source": "GITenberg, public-domain plays",
                "method": "Split by entire play. Retain dialogue by indentation, remove notes and stage directions, format speakers as in Tiny Shakespeare.",
                "plays": [], "splits": {}, "shared_normalized_64_letter_spans": {}}
    for split, name, rev, digest, a, b, margin in PLAYS:
        filename = name.rsplit("_", 1)[1]+".txt"
        url = f"https://raw.githubusercontent.com/GITenberg/{name}/{rev}/{filename}"
        raw = read_source(cache/filename, url, digest)
        text = clean(raw, a, b, margin)
        outputs[split].append(text)
        manifest["plays"].append(dict(split=split, url=url, sha256=digest,
                                      lines_inclusive=[a, b], chars=len(text)))
    spans = {}
    for split, parts in outputs.items():
        text = "\n".join(parts)
        spans[split] = ngrams(text)
        out = text.encode("ascii")
        (dest/f"{split}.txt").write_bytes(out)
        manifest["splits"][split] = dict(chars=len(text), sha256=sha(out))
    for left, right in itertools.combinations(spans, 2):
        n = len(spans[left] & spans[right])
        manifest["shared_normalized_64_letter_spans"][left+"_"+right] = n
        if n:
            raise ValueError(f"{n} shared normalized spans between {left} and {right}")
    (dest/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(manifest["splits"])


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "."))
