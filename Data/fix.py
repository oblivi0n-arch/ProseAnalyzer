# temporary fix for sentences in the datasets

import re, csv

pat = re.compile(r'^([^,]+),(.*?),(Assertion|Illustration|Qualification),(.*)$')

def unq(s):
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('""', '"')
    return s

with open('in.csv', encoding='utf-8') as f, \
     open('out.csv', 'w', encoding='utf-8', newline='') as g:
    w = csv.writer(g, quoting=csv.QUOTE_MINIMAL)
    w.writerow(['doc', 'text', 'label', 'note'])
    for line in f:
        line = line.rstrip('\n')
        if not line or line.startswith('doc,'):
            continue
        m = pat.match(line)
        if not m:
            print('BAD LINE:', line); continue
        doc, text, label, note = m.groups()
        text, note = unq(text), unq(note)
        if len(text.split()) < 4:   # reguła: fragmenty <4 słów wykluczone
            continue
        w.writerow([doc, text, label, note])
