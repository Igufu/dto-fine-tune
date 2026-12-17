"""Builds the NER training data from the manual IG 2.0 coding of DS 31.

Source: sources/PLAN_INSUMO_automatizado_v1-1.csv (cp850), one row per coded
institutional statement; the coding rules are in sources/Notas guia_IG2_DS31*.pdf.

One example per unique Raw Statement, with every coded component of every row
that codes it (or codes a statement contained in it). Bracketed text is inferred
by the coder, not literal ("[Titulares de] buses", "[deberá]"), so it never
becomes a span. A component whose literal text cannot be located in a statement
drops that statement from that component's dataset rather than leave a hole.
"""
import csv
import io
import json
import re
import string
import unicodedata
from collections import Counter, defaultdict

CSV_PATH = 'sources/PLAN_INSUMO_automatizado_v1-1.csv'
OUTPUT_DIR = 'labeled_data'

# dataset name -> (CSV column, label names). Label ids: 0 = O, 1 = B, 2 = I.
COMPONENTS = {
    'deontic': ('Deontic', ['O', 'B-DEO', 'I-DEO']),
    'aim': ('Aim', ['O', 'B-AIM', 'I-AIM']),
    'attribute': ('Attribute', ['O', 'B-ATTR', 'I-ATTR']),
    'object': ('Direct Object (Content)', ['O', 'B-DOBJ', 'I-DOBJ']),
}

PUNCT = set(string.punctuation + '¿¡«»')
LEADING_ARTICLE = re.compile(r'(?:el|la|los|las)\s+', re.IGNORECASE)
# forms an infinitive Aim takes in the decree (accent-folded): future, participle,
# nominalization ("desarrollar" -> "desarrollará", "fiscalizar" -> "fiscalizada",
# "fiscalización", "cumplir" -> "cumplimiento")
AIM_ENDINGS = {
    'ar': 'ara|aran|ado|ada|ados|adas|acion|aciones|amiento|amientos',
    'er': 'era|eran|ido|ida|idos|idas|imiento|imientos',
    'ir': 'ira|iran|ido|ida|idos|idas|imiento|imientos|cion|ciones',  # distribuir -> distribución
}
CLITIC = '(?:se|lo|la|los|las|le|les)?'  # "debiendo informarse"
# any form of the coded modal, same polarity (accent-folded)
DEONTIC_FAMILIES = [
    ('solo pod', r'(?:solo|solamente|unicamente) (?:podra|podran|puede|pueden)'),
    ('no pod', r'no (?:se )?(?:podra|podran|puede|pueden)'),
    ('no deb', r'no (?:se )?(?:debera|deberan|debe|deben)'),
    ('pod', r'(?:podra|podran|puede|pueden)'),
    ('deb', r'(?:debera|deberan|debe|deben)'),
]


def norm_ws(s):
    return re.sub(r'\s+', ' ', s).strip()


def fold(s):
    """Lowercase, accents stripped, same length as s (so offsets carry over)."""
    return ''.join(unicodedata.normalize('NFD', c)[0] for c in s).lower()


def literal_pieces(value):
    """'[Titulares de] buses' -> ['buses']; 'fiscalizar [AND] denunciar' -> both verbs."""
    pieces = []
    for part in re.split(r'\[[^\]]*\]|;', value):
        part = norm_ws(part).strip(' ,.:;')
        if part:
            pieces.append(part)
    return pieces


def patterns_for(piece, component):
    """Regexes (accent-folded), most literal first."""
    p = fold(piece)
    pats = [re.escape(p)]
    stem, ending = p[:-2], p[-2:]
    if component == 'aim' and ' ' not in p and ending in AIM_ENDINGS and len(stem) >= 3:
        pats.append(re.escape(p) + CLITIC)
        pats.append(re.escape(stem) + f'(?:{AIM_ENDINGS[ending]}){CLITIC}')
    if component == 'deontic':
        for key, family in DEONTIC_FAMILIES:
            if p.startswith(key) or (key in ('pod', 'deb') and key in p):
                pats.append(family)
                break
    if component in ('attribute', 'object') and len(p) > 4:  # singular / plural
        pats.append(re.escape(p[:-2]) + 'es?' if p.endswith('es') else re.escape(p) + '(?:es|s)?')
    return pats


def find_all(piece, text_f, component, lo, hi):
    """Occurrences inside text[lo:hi]; failing that, anywhere in the text (a
    statement embedded in a longer one often has its actor outside the embed)."""
    for a, b in ((lo, hi), (0, len(text_f))):
        for pat in patterns_for(piece, component):
            hits = [(m.start() + a, m.end() + a) for m in
                    re.finditer(rf'(?<!\w){pat}(?!\w)', text_f[a:b])]
            if hits:
                return hits
    return []


def maybe_mentioned(piece, text_f):
    """A word sharing the first 5 letters of the piece's longest word: the text may
    mention the component in a form we cannot match, so its label is unreliable."""
    longest = max(fold(piece).split(), key=len)
    return len(longest) >= 5 and re.search(rf'(?<!\w){re.escape(longest[:5])}', text_f)


def pick(hits, anchor, side, used):
    """Choose the occurrence nearest the anchor on the preferred side. `used`
    (spans already taken) is only passed for deontic/aim, where each row tends
    to have its own modal and verb; actors and objects are shared across rows."""
    def score(h):
        if anchor is None:
            dist = h[0]
        elif side == 'after':
            dist = h[0] - anchor if h[0] >= anchor else 10_000 + anchor - h[0]
        else:
            dist = anchor - h[1] if h[1] <= anchor else 10_000 + h[1] - anchor
        return (h in used, dist)
    return min(hits, key=score)


def place_row(row, text, text_f, lo, hi, spans, failed, implicit):
    """Locate one CSV row's components inside text[lo:hi]. When a value occurs
    more than once, the row's own word order decides: modal, then Aim after it,
    then Direct Object after the Aim; the Attribute comes before the modal."""
    placed = {}  # component -> (start, end) of its first piece in this row

    def anchor_for(comp):
        if comp == 'aim' and 'deontic' in placed:
            return placed['deontic'][1], 'after'
        if comp == 'object' and 'aim' in placed:
            return placed['aim'][1], 'after'
        if comp == 'attribute':
            first = placed.get('deontic') or placed.get('aim')
            if first:
                return first[0], 'before'
        return None, None

    for comp in ('deontic', 'aim', 'object', 'attribute'):
        anchor, side = anchor_for(comp)
        for piece in literal_pieces(row[COMPONENTS[comp][0]]):
            hits = find_all(piece, text_f, comp, lo, hi)
            if not hits:
                # unbracketed but implicit (carried over from an earlier statement,
                # "se prohíbe" coded "no podrá"): no span. Drop only if the text
                # may still mention it in a form we cannot match.
                if maybe_mentioned(piece, text_f) and comp != 'deontic':
                    failed[comp].append((piece, text[:80]))
                else:
                    implicit[comp] += 1
                continue
            s, e = pick(hits, anchor, side, spans[comp] if comp in ('deontic', 'aim') else set())
            while (m := LEADING_ARTICLE.match(text, s, e)):
                s = m.end()
            spans[comp].add((s, e))
            placed.setdefault(comp, (s, e))


def tokenize(text):
    """Space split, punctuation peeled into its own token. Returns [(start, end)]."""
    out = []
    for m in re.finditer(r'\S+', text):
        s, e = m.start(), m.end()
        a, b = s, e
        while a < b and text[a] in PUNCT:
            a += 1
        while b > a and text[b - 1] in PUNCT:
            b -= 1
        out += [(k, k + 1) for k in range(s, a)]
        if a < b:
            out.append((a, b))
        out += [(k, k + 1) for k in range(b, e)]
    return out


def tags_for(tokens, spans):
    tags = []
    for s, _ in tokens:
        tag = 0
        for a, b in spans:
            if a <= s < b:
                tag = 1 if s == a else 2
                break
        tags.append(tag)
    return tags


def load_rows():
    with open(CSV_PATH, 'rb') as f:
        return list(csv.DictReader(io.StringIO(f.read().decode('cp850'))))


def build():
    rows = load_rows()
    by_text = defaultdict(list)
    for r in rows:
        by_text[norm_ws(r['Raw Statement'])].append(r)
    texts = list(by_text)

    datasets = {name: [] for name in COMPONENTS}
    stats = Counter()
    all_failed = defaultdict(list)
    implicit = Counter()
    records = []
    for text in texts:
        text_f = fold(text)
        spans = defaultdict(set)
        failed = defaultdict(list)
        ids = []
        # rows coding this text, plus rows coding a statement contained in it
        for inner in texts:
            lo = text.find(inner)
            if lo < 0:
                continue
            for r in by_text[inner]:
                ids.append(r['Statement No.'])
                place_row(r, text, text_f, lo, lo + len(inner), spans, failed, implicit)
        tokens = tokenize(text)
        words = [text[s:e] for s, e in tokens]
        # character spans in the whitespace-normalized text; None = unreliable
        records.append({'text': text, 'statements': sorted(set(ids), key=int),
                        'spans': {n: None if failed[n] else sorted(spans[n]) for n in COMPONENTS}})
        for name in COMPONENTS:
            if failed[name]:
                stats[f'{name}_dropped'] += 1
                all_failed[name] += failed[name]
                continue
            datasets[name].append({
                'tokens': words,
                'ner_tags': tags_for(tokens, sorted(spans[name])),
                'statements': sorted(set(ids), key=int),
            })
    return datasets, stats, all_failed, implicit, records


def main():
    datasets, stats, failed, implicit, _ = build()
    for name, (column, label_names) in COMPONENTS.items():
        ds = datasets[name]
        with open(f'{OUTPUT_DIR}/{name}.jsonl', 'w', encoding='utf-8') as f:
            for row in ds:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        n_spans = sum(r['ner_tags'].count(1) for r in ds)
        empty = sum(1 for r in ds if 1 not in r['ner_tags'])
        print(f'{name:<10} {len(ds)} examples ({empty} with no span), {n_spans} spans, '
              f'{implicit[name]} values implicit (no span), '
              f'{stats[name + "_dropped"]} statements dropped (possible unmatched mention) '
              f'-> {OUTPUT_DIR}/{name}.jsonl')
        for piece, ctx in failed[name][:3]:
            print(f'    not found: {piece!r} in {ctx!r}...')


if __name__ == '__main__':
    main()
