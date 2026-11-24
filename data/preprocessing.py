"""Convert the local EstGEC dev/test level directories into JSONL pairs.

Run with: python3 data/preprocessing.py
Only Python's standard library is required.
"""
import json
import re
from itertools import product
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SPLITS = ('dev', 'test')
LEVELS = ('A2', 'B1', 'B2', 'C1')


def detokenize(tokens):
    """Use the notebook's conservative punctuation-spacing normalization."""
    return re.sub(r'\s+([,.!?;:])', r'\1', ' '.join(tokens))


def m2_to_corrected(m2_block, issues=None):
    """Return unique targets, keeping annotators and their alternatives separate.

    Larger replacement spans supersede contained edits (e.g. word-order edits
    already include morphology corrections). Crossing spans and conflicting
    replacements of the same span are ambiguous: omit that annotator and log it.
    Insertions strictly inside a replaced span are subsumed; boundary insertions
    are retained. Multiple insertions at a boundary follow the original notebook's
    right-to-left application order. No-op annotators yield the source sentence.
    """
    issues = [] if issues is None else issues
    lines = [line.strip() for line in m2_block.splitlines() if line.strip()]
    sources = [line[2:].split() for line in lines if line.startswith('S ')]
    if len(sources) != 1:
        raise ValueError('Expected exactly one S line per M2 block')
    original = sources[0]
    groups = {}
    for line in lines:
        if line.startswith('S '):
            continue
        if not line.startswith('A '):
            raise ValueError(f'Unexpected M2 line: {line!r}')
        parts = line.split('|||')
        if len(parts) == 5 and re.fullmatch(r'-NONE-\|\|\d+', parts[-1]):
            # A known corpus typo: two pipes before the annotator instead of three.
            tail, annotator = parts.pop().rsplit('||', 1)
            parts.extend((tail, annotator))
            issues.append({'annotator': annotator, 'reason': 'repaired annotator delimiter'})
        if len(parts) != 6:
            raise ValueError(f'Expected six annotation fields: {line!r}')
        start, end = map(int, parts[0][2:].split())
        annotator = parts[-1].strip()
        edits = groups.setdefault(annotator, [])
        if parts[1].lower() == 'noop':
            continue
        if not 0 <= start <= end <= len(original):
            raise ValueError(f'Invalid edit span: {line!r}')
        replacements = tuple(tuple(alt.split()) if alt.strip() != '-NONE-' else ()
                             for alt in parts[2].split('||'))
        edit = (start, end, replacements)
        if edit not in edits:
            edits.append(edit)

    targets = []
    for annotator, edits in (groups or {'unannotated': []}).items():
        # Drop smaller edits whose original-token span is covered by a larger one.
        retained = [x for x in edits if not any(
            y[0] < x[0] < y[1] if x[0] == x[1] else
            (y[0] <= x[0] and x[1] <= y[1] and y[:2] != x[:2])
            for y in edits if y is not x)]
        conflict = any(max(x[0], y[0]) < min(x[1], y[1])
                       for i, x in enumerate(retained) for y in retained[i + 1:])
        if conflict:
            issues.append({'annotator': annotator, 'reason': 'overlapping replacement spans',
                           'source': detokenize(original)})
            continue
        for combination in product(*(edit[2] for edit in retained)):
            corrected = original.copy()
            chosen = [(s, e, replacement)
                      for (s, e, _), replacement in zip(retained, combination)]
            for start, end, replacement in sorted(chosen, key=lambda x: x[:2], reverse=True):
                corrected[start:end] = replacement
            target = detokenize(corrected)
            if target not in targets:
                targets.append(target)
    return targets


def m2_to_jsonl(m2_file, output, seen_pairs=None, issues=None):
    """Append a file's pairs to an open text stream; return conversion counts."""
    seen_pairs = set() if seen_pairs is None else seen_pairs
    issues = [] if issues is None else issues
    counts = {'sentences': 0, 'pairs': 0, 'duplicates': 0, 'sentences_without_targets': 0}
    content = Path(m2_file).read_text(encoding='utf-8-sig').strip()
    for index, block in enumerate(re.split(r'\n\s*\n', content) if content else [], 1):
        local_issues = []
        try:
            targets = m2_to_corrected(block, local_issues)
        except ValueError as exc:
            raise ValueError(f'{m2_file}, block {index}: {exc}') from exc
        issues.extend(dict(issue, file=str(m2_file), block=index) for issue in local_issues)
        source = detokenize(next(line.strip()[2:].split() for line in block.splitlines()
                                 if line.strip().startswith('S ')))
        counts['sentences'] += 1
        if not targets:
            counts['sentences_without_targets'] += 1
        for target in targets:
            pair = (source, target)
            if pair in seen_pairs:
                counts['duplicates'] += 1
                continue
            seen_pairs.add(pair)
            output.write(json.dumps({'input': source, 'target': target}, ensure_ascii=False) + '\n')
            counts['pairs'] += 1
    return counts


def convert_corpus(corpus_dir=DATA_DIR / 'EstGEC-L2-Corpus', output_dir=DATA_DIR / 'jsonl'):
    """Create exactly eight deterministic JSONL files plus a JSON audit report.

    Aggregate source_* files (including level-prefixed copies) are excluded;
    only individual M2 documents directly inside each level directory are read.
    Duplicate input/target pairs are removed within each split/level only.
    """
    corpus_dir, output_dir = Path(corpus_dir), Path(output_dir)
    groups = []
    for split in SPLITS:
        for level in LEVELS:
            folder = corpus_dir / split / level
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            candidates = sorted(p for p in folder.iterdir() if p.suffix in ('.txt', '.m2'))
            files = [p for p in candidates if 'source_' not in p.name.lower()]
            if not files:
                raise ValueError(f'No M2 documents in {folder}')
            groups.append((split, level, files, [p.name for p in candidates if p not in files]))
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {'schema': {'input': 'original sentence', 'target': 'corrected sentence'},
              'outputs': [], 'issues': []}
    for split, level, files, excluded in groups:
        output_path = output_dir / f'{split}_{level}.jsonl'
        temporary = output_path.with_suffix('.jsonl.tmp')
        total = dict.fromkeys(('sentences', 'pairs', 'duplicates', 'sentences_without_targets'), 0)
        seen = set()
        try:
            with temporary.open('w', encoding='utf-8', newline='\n') as output:
                for path in files:
                    counts = m2_to_jsonl(path, output, seen, report['issues'])
                    for key, value in counts.items():
                        total[key] += value
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
        report['outputs'].append(dict(split=split, level=level, output=output_path.name,
                                      files=len(files), excluded=excluded, **total))
    (output_dir / 'conversion_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    report = convert_corpus()
    for row in report['outputs']:
        print(f"{row['output']}: {row['files']} files, {row['sentences']} sentences, {row['pairs']} pairs")
    print(f"Audit entries: {len(report['issues'])}; see jsonl/conversion_report.json")
