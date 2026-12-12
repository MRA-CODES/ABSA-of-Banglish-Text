import glob, re

def find_file(names):
    if isinstance(names, str):
        names = [names]
    for name in names:
        for root in ['/kaggle/input', '.']:
            hits = glob.glob(root + '/**/' + name, recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(str(names) + ' not found (did you add the dataset as Input?)')

def norm_aspect(a):
    return re.sub(r'\s+', '_', a.strip().lower())

def parse_output(text):
    # text -> (sarcasm or None, [(aspect, sentiment, reason)], bad_lines)
    sarcasm, items, bad = None, [], []
    for line in str(text).strip().splitlines():
        line = line.strip()
        low = line.lower()
        if not line or low == 'none':
            continue
        if low.startswith('sarcasm:'):
            sarcasm = low.split(':', 1)[1].strip().startswith('y')
            continue
        parts = [p.strip() for p in line.split('|', 2)]
        if len(parts) < 2 or parts[1].lower() not in ('positive', 'negative', 'neutral'):
            bad.append(line)
            continue
        items.append((norm_aspect(parts[0]), parts[1].lower(), parts[2] if len(parts) == 3 else ''))
    return sarcasm, items, bad

def load_split(split):
    import pandas as pd
    path = find_file([split + '_upgraded.csv', split + '.csv'])
    print(f'Loaded {split} split from: {path}')
    df = pd.read_csv(path)
    low = {c.lower(): c for c in df.columns}
    def pick(*keys):
        for l, c in low.items():
            if any(k in l for k in keys):
                return c
        raise KeyError('no column like ' + str(keys) + ' in ' + str(list(df.columns)))
    c_text, c_sar, c_out = pick('text', 'sentence', 'comment'), pick('sarc', 'scarc'), pick('draft', 'output', 'answer')
    rows = []
    for _, r in df.iterrows():
        ans = '' if pd.isna(r[c_out]) else str(r[c_out]).strip()
        lines = [l.strip() for l in ans.splitlines() if l.strip()] or ['none']
        sar = str(r[c_sar]).strip().lower().startswith('y')
        rows.append({'text': str(r[c_text]).strip(), 'sarcasm': sar,
                     'target': 'sarcasm: ' + ('yes' if sar else 'no') + '\n' + '\n'.join(lines),
                     'items': parse_output(ans)[1]})
    return rows

def aspect_list(rows):
    return sorted({a for r in rows for a, _, _ in r['items']})

def instruction(aspects):
    allowed = ('Allowed aspects: ' + ', '.join(aspects) + '.\n') if len(aspects) <= 50 else ''
    return ('You analyse Bengali-English code-mixed social media text (Bengali written in English letters).\n'
            'Find every aspect the writer gives an opinion about, with its sentiment (positive, negative or neutral) and a reason. Also check if the input text is sarcastic by checking the whole text meaning\n'
            'Label the intended meaning: if the text is sarcastic, give the real sentiment.\n'
            + allowed +
            'Answer in this format:\nsarcasm: yes or no\naspect | sentiment | reason   (one line per aspect)\n'
            'If there is no opinion, write: none')

def build_messages(text, aspects):
    return [{'role': 'system', 'content': instruction(aspects)},
            {'role': 'user', 'content': 'Comment: ' + text + '\nAnswer:'}]

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0

def score(rows, raws):
    a = [0, 0, 0]; s = [0, 0, 0]; sar = [0, 0, 0]
    ok = n_sent = bad = exact = sar_ok = 0
    for r, raw in zip(rows, raws):
        sp, items, errs = parse_output(raw)
        bad += bool(errs) or sp is None
        g = {x[0]: x[1] for x in r['items']}; p = {x[0]: x[1] for x in items}
        a[0] += len(set(g) & set(p)); a[1] += len(set(p) - set(g)); a[2] += len(set(g) - set(p))
        gs, ps = set(g.items()), set(p.items())
        s[0] += len(gs & ps); s[1] += len(ps - gs); s[2] += len(gs - ps)
        for k in set(g) & set(p):
            n_sent += 1; ok += g[k] == p[k]
        exact += gs == ps
        sar_ok += bool(sp) == r['sarcasm']
        sar[0] += r['sarcasm'] and bool(sp); sar[1] += (not r['sarcasm']) and bool(sp); sar[2] += r['sarcasm'] and not sp
    n = max(len(rows), 1)
    return {'rows': len(rows), 'aspect_F1': round(prf(*a), 3), 'aspect+sentiment_F1': round(prf(*s), 3),
            'sentiment_acc': round(ok / n_sent, 3) if n_sent else 0.0, 'exact_match': round(exact / n, 3),
            'sarcasm_acc': round(sar_ok / n, 3), 'sarcasm_F1': round(prf(*sar), 3), 'format_errors': round(bad / n, 3)}
