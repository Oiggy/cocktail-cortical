"""Phoneme alignment and the context-based cohort model for the Alice stimuli: what the level-3 predictors
(phoneme, phoneme-surprisal, cohort-entropy) are made from.

Steps (regularization/cluster/reg_alice_language.sbatch runs them in order; the environments and models come from
regularization/cluster/setup_language_env.sh):

1. corpus   The 12 segments' audio with their words, one interval per sentence (from the dataset's word table), as
            the input of the Montreal Forced Aligner (MFA; McAuliffe et al. 2017 Interspeech), in ALIGNMENT_DIR/corpus.
2. MFA      `mfa align` with the english_us_arpa acoustic model and pronunciation dictionary (words missing from the
            dictionary get a pronunciation from the english_us_arpa G2P model): one TextGrid per segment, with the
            start and end of every word and phoneme, in ALIGNMENT_DIR/mfa.
3. cohort   The aligned phonemes of every word in the word table, and for each phoneme its surprisal and the cohort
            entropy after it, from the context-based cohort model (Brodbeck et al. 2022 eLife, "sentence" context):
            ALIGNMENT_DIR/cohort.csv (one row per phoneme) and ALIGNMENT_DIR/words.csv (one row per word).

The cohort model. While a word is heard phoneme by phoneme, the cohort is the set of words whose pronunciation starts
with the phonemes heard so far (Marslen-Wilson 1987). Each word in the cohort has a probability; here it is the
probability of the word given the story so far, from a language model (GPT-2 XL; Radford et al. 2019), as in the
hierarchical model of Heilbron et al. (2022 PNAS); Brodbeck et al. (2022 eLife) built the same context-based
("sentence") cohort model with a 5-gram model. For the k-th phoneme of a word, with C_k the cohort after
it and p the probabilities:
    phoneme surprisal  = -log2( sum(p over C_k) / sum(p over C_k-1) )   how unexpected the phoneme is
    cohort entropy     = entropy of p over C_k, normalised to sum 1       how uncertain the word still is
C_0 is the whole lexicon, so the first phoneme of a word is already predicted by the context.

The lexicon: the words of the MFA english_us_arpa pronunciation dictionary that have a frequency in wordfreq (Speer
2022), each with its pronunciations (stress marks removed), plus every word of the story with the pronunciation MFA
aligned.

Word probabilities from GPT-2. GPT-2 predicts word pieces (tokens), and most lexicon words are more than one token.
Running GPT-2 on every word of a 100,000-word lexicon at every word of the story is not practical, so each word's
probability is taken from GPT-2's prediction for its first token, shared among the words that start with that token
in proportion to their frequency (wordfreq):
    p(word | context) = sum over spellings s of the word (lower case, capitalised) of
                        P_GPT2(first token of s | context) * freq(word) / sum of freq over spellings with that token
This keeps every lexicon word in the cohort, with the context deciding which first pieces are likely. words.csv keeps,
for comparison, the exact GPT-2 surprisal of each story word (the product over all its tokens); `check` reports how
closely the two agree.

The story text given to GPT-2 is the word table's words in order, with a full stop at the end of each sentence (the
table has no other punctuation), from the start of the chapter (segments follow each other), in overlapping
windows of 1024 tokens (GPT-2's longest context; Heilbron et al. 2022 also used windows), so every word has at least
512 tokens of context, or all of the story before it.

    python regularization/alice_language.py corpus    # step 1
    python regularization/alice_language.py paths     # corpus and MFA output folders (for the job script)
    python regularization/alice_language.py cohort    # step 3 (needs the MFA output)
    python regularization/alice_language.py check     # how well the alignment and the approximation agree
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import wave
from bisect import bisect_left
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P
import alice

CORPUS_DIR = alice.ALIGNMENT_DIR / 'corpus'
MFA_DIR = alice.ALIGNMENT_DIR / 'mfa'
COHORT_TABLE = alice.ALIGNMENT_DIR / 'cohort.csv'
WORD_TABLE = alice.ALIGNMENT_DIR / 'words.csv'
SPEAKER = 'alice'  # the TextGrid tier name, which MFA takes as the speaker
SILENCE = {'', 'sil', 'sp', 'spn', '<eps>'}  # MFA's labels for silence and unknown speech
UNKNOWN = {'<unk>', 'spn'}
PAD = 0.15  # s of audio kept before and after each sentence


def mfa_dictionary() -> Path:
    "The english_us_arpa pronunciation dictionary as `mfa model download` saves it"
    root = Path(os.environ.get('MFA_ROOT_DIR', '~/Documents/MFA')).expanduser()
    return root / 'pretrained_models' / 'dictionary' / f'{P.COHORT_MFA_MODEL}.dict'


def spelling(word: str) -> str:
    "A word as the corpus gives it to MFA and as the lexicon stores it: lower case, letters and apostrophes"
    return re.sub(r"[^a-z']", '', word.lower()).strip("'")


def letters(word: str) -> str:
    "For matching MFA's words to the word table's: letters only (MFA may split clitics such as 's)"
    return re.sub(r'[^a-z]', '', word.lower())


def words() -> 'pd.DataFrame':
    "The word table in story order, with the row's index kept as `row`"
    table = alice.word_table().reset_index().rename(columns={'index': 'row'})
    return table.sort_values(['Segment', 'onset'], kind='stable').reset_index(drop=True)


def wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except wave.Error:  # not plain PCM
        import soundfile
        return soundfile.info(str(path)).duration


# --- Step 1: the corpus for MFA ---

def sentences(rows) -> list[tuple[float, float, str]]:
    "(start, end, text) per sentence of one segment, padded, without overlap"
    groups = []
    for _, group in rows.groupby((rows['Sentence'] != rows['Sentence'].shift()).cumsum(), sort=False):
        text = ' '.join(w for w in map(spelling, group['Word']) if w)
        groups.append([group['onset'].min(), group['offset'].max(), text])
    out = []
    for i, (onset, offset, text) in enumerate(groups):
        start, end = onset - PAD, offset + PAD
        if i > 0:
            start = max(start, (groups[i - 1][1] + onset) / 2)
        if i + 1 < len(groups):
            end = min(end, (offset + groups[i + 1][0]) / 2)
        out.append((start, end, text))
    return out


def write_textgrid(path: Path, duration: float, intervals: list[tuple[float, float, str]], tier: str) -> None:
    "A long-format Praat TextGrid with one interval tier; the gaps between intervals are empty intervals"
    full, t = [], 0.0
    for start, end, text in intervals:
        start, end = max(start, t), min(end, duration)
        if end <= start:
            continue
        if start > t:
            full.append((t, start, ''))
        full.append((start, end, text))
        t = end
    if t < duration:
        full.append((t, duration, ''))
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', '', 'xmin = 0', f'xmax = {duration}',
             'tiers? <exists>', 'size = 1', 'item []:', '    item [1]:', '        class = "IntervalTier"',
             f'        name = "{tier}"', '        xmin = 0', f'        xmax = {duration}',
             f'        intervals: size = {len(full)}']
    for i, (start, end, text) in enumerate(full, 1):
        lines += [f'        intervals [{i}]:', f'            xmin = {start}', f'            xmax = {end}',
                  f'            text = "{text}"']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_corpus() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    table = words()
    for segment in alice.SEGMENTS:
        wav = alice.STIMULUS_DIR / f'{segment}.wav'
        target = CORPUS_DIR / f'{segment}.wav'
        if not target.exists():
            shutil.copy(wav, target)
        rows = table[table['Segment'] == segment]
        intervals = sentences(rows)
        write_textgrid(CORPUS_DIR / f'{segment}.TextGrid', wav_duration(wav), intervals, SPEAKER)
        print(f"segment {segment}: {len(rows)} words in {len(intervals)} sentences")
    print(f"MFA corpus ready: {CORPUS_DIR}")


# --- Reading MFA's output ---

def read_textgrid(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    "The interval tiers of a long-format TextGrid: {tier name: [(start, end, text), ...]}"
    tiers, name, xmin, xmax = {}, None, 0.0, 0.0
    for line in path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if s.startswith('name ='):
            name = s.split('=', 1)[1].strip().strip('"')
            tiers[name] = []
        elif name is None:
            continue
        elif s.startswith('xmin ='):
            xmin = float(s.split('=', 1)[1])
        elif s.startswith('xmax ='):
            xmax = float(s.split('=', 1)[1])
        elif s.startswith('text ='):
            tiers[name].append((xmin, xmax, s.split('=', 1)[1].strip()[1:-1].replace('""', '"')))
    return tiers


def _tier(tiers: dict, kind: str) -> list:
    "The words or phones tier (MFA names it 'words', or '<speaker> - words' with several speakers)"
    for name, intervals in tiers.items():
        if name == kind or name.endswith(f' - {kind}'):
            return intervals
    raise ValueError(f"no {kind!r} tier in {list(tiers)}")


def aligned() -> tuple['pd.DataFrame', 'pd.DataFrame']:
    """MFA's words matched to the word table's, in order, and their phonemes. Returns (words, phonemes):
    words: one row per word-table word (row, segment, word, onset (table), mfa_onset, mfa_offset, n_phones);
    phonemes: one row per phoneme (row, segment, word, position (1 = first), phone, onset, offset)."""
    import pandas as pd
    table = words()
    word_rows, phone_rows = [], []
    for segment in alice.SEGMENTS:
        path = MFA_DIR / f'{segment}.TextGrid'
        if not path.exists():
            found = sorted(MFA_DIR.rglob(f'{segment}.TextGrid'))
            if not found:
                raise FileNotFoundError(f"no MFA output for segment {segment} in {MFA_DIR}")
            path = found[0]
        tiers = read_textgrid(path)
        mfa_words = [w for w in _tier(tiers, 'words') if w[2].strip() not in SILENCE - UNKNOWN]
        phones = [p for p in _tier(tiers, 'phones') if p[2].strip() not in SILENCE]
        i = 0
        for _, row in table[table['Segment'] == segment].iterrows():
            key = letters(row['Word'])
            if not key:
                word_rows.append({'row': row['row'], 'segment': segment, 'word': row['Word'], 'onset': row['onset'],
                                  'mfa_onset': np.nan, 'mfa_offset': np.nan, 'n_phones': 0})
                continue
            taken, text = [], ''
            while text != key:
                if i >= len(mfa_words) or len(text) > len(key):
                    context = ' '.join(w[2] for w in mfa_words[max(0, i - 5):i + 5])
                    raise ValueError(f"segment {segment}: cannot match the word table's {row['Word']!r} "
                                     f"(row {row['row']}) to MFA's words near: {context}")
                start, end, label = mfa_words[i]
                i += 1
                taken.append((start, end))
                if label.strip() in UNKNOWN and not text:
                    break  # an unknown word stands for the table's word
                text += letters(label)
            onset, offset = taken[0][0], taken[-1][1]
            inside = [p for p in phones if p[0] >= onset - 1e-6 and p[1] <= offset + 1e-6]
            word_rows.append({'row': row['row'], 'segment': segment, 'word': row['Word'], 'onset': row['onset'],
                              'mfa_onset': onset, 'mfa_offset': offset, 'n_phones': len(inside)})
            for k, (start, end, phone) in enumerate(inside, 1):
                phone_rows.append({'row': row['row'], 'segment': segment, 'word': row['Word'], 'position': k,
                                   'phone': strip_stress(phone), 'onset': start, 'offset': end})
        if i < len(mfa_words):
            print(f"segment {segment}: {len(mfa_words) - i} MFA words left over after the word table's last word")
    return pd.DataFrame(word_rows), pd.DataFrame(phone_rows)


def strip_stress(phone: str) -> str:
    "ARPAbet without the stress digit (AH0 -> AH): the cohort is defined by phoneme identity"
    return re.sub(r'\d', '', phone.strip())


# --- Step 3: the context-based cohort model ---

def read_dictionary(path: Path) -> dict[str, set[tuple[str, ...]]]:
    """{spelling: {pronunciation, ...}} from an MFA dictionary (word, optional probability columns, then the phones;
    tab-separated)"""
    lexicon = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 2:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
        word = spelling(parts[0])
        if not word or word != parts[0].lower().strip("'"):
            continue  # entries with other characters (digits, hyphens, ...) cannot occur in the corpus
        phones = tuple(strip_stress(p) for p in parts[-1].split())
        if phones:
            lexicon.setdefault(word, set()).add(phones)
    return lexicon


class Lexicon:
    """The words, their prior frequency and pronunciations, the pronunciations sorted so that a cohort (the entries
    starting with given phonemes) is one contiguous range"""

    def __init__(self, dictionary: dict, story: dict[str, set[tuple[str, ...]]]):
        from wordfreq import word_frequency
        freq = {w: word_frequency(w, 'en') for w in dictionary}
        prons = {w: set(p) for w, p in dictionary.items() if freq[w] > 0}
        floor = min(f for f in freq.values() if f > 0) / 2
        added = 0
        for word, ps in story.items():
            if word not in prons:
                prons[word] = set()
                freq[word] = freq.get(word) or word_frequency(word, 'en') or floor
                added += 1
            prons[word] |= ps
        self.words = sorted(prons)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.freq = np.array([freq[w] for w in self.words])
        entries = sorted((p, self.index[w]) for w in self.words for p in prons[w])
        self.prons = [p for p, _ in entries]
        self.entry_word = np.array([i for _, i in entries])
        self.n_prons = np.bincount(self.entry_word, minlength=len(self.words))
        print(f"lexicon: {len(self.words)} words, {len(self.prons)} pronunciations "
              f"({added} story words not in the dictionary or wordfreq added)")

    def ranges(self, pron: tuple[str, ...]) -> list[tuple[int, int]]:
        "The entry range of the cohort after each number of phonemes, 0 (the whole lexicon) to len(pron)"
        out = [(0, len(self.prons))]
        for k in range(1, len(pron) + 1):
            prefix = pron[:k]
            out.append((bisect_left(self.prons, prefix), bisect_left(self.prons, prefix + ('￿',))))
        return out

    def first_token_map(self, tokenizer):
        """Sparse (words x vocabulary) matrix M with p(word | context) = M @ P(first token | context): each spelling
        (' word', ' Word') gets its first token's probability, shared among the spellings with that first token in
        proportion to word frequency"""
        from scipy import sparse
        spellings = [(i, ' ' + w) for i, w in enumerate(self.words)]
        spellings += [(i, ' ' + w[0].upper() + w[1:]) for i, w in enumerate(self.words) if w[0].isalpha()]
        first = [ids[0] for ids in tokenizer([s for _, s in spellings], add_special_tokens=False)['input_ids']]
        rows = np.array([i for i, _ in spellings])
        cols = np.array(first)
        weights = self.freq[rows]
        totals = np.bincount(cols, weights=weights, minlength=len(tokenizer))
        values = weights / totals[cols]
        return sparse.csr_matrix((values, (rows, cols)), shape=(len(self.words), len(tokenizer)))


# The word table splits contractions into two words ("I'll" -> "I", "ll"; "don't" -> "don", "t"). For GPT-2 the
# second piece is written as English writes it ("'ll", attached to the word before), and the cohort model hears the
# two pieces as one spoken word ("i'll", as the pronunciation dictionary has it).
CLITICS = {'s', 't', 'll', 've', 're', 'd', 'm'}


def is_clitic(table, i: int) -> bool:
    "Word i is the second piece of a contraction: a clitic right after a word of the same segment"
    return (i > 0 and str(table['Word'].iat[i]).strip().lower() in CLITICS
            and table['Segment'].iat[i] == table['Segment'].iat[i - 1])


def spoken_words(table) -> list[list[int]]:
    "The word-table positions of each spoken word: one position, or two for a contraction"
    units = []
    for i in range(len(table)):
        if units and is_clitic(table, i):
            units[-1].append(i)
        else:
            units.append([i])
    return units


def story_tokens(table, tokenizer):
    """The story as GPT-2 tokens: end-of-text, then ' word' per word-table word ("'ll" for the second piece of a
    contraction), '.' after each sentence's last word. Returns (ids, start, stop): word i is ids[start[i]:stop[i]]."""
    ids, start, stop = [tokenizer.eos_token_id], [], []
    sentence = list(zip(table['Segment'], table['Sentence']))
    for i, word in enumerate(table['Word']):
        start.append(len(ids))
        text = "'" + str(word).strip() if is_clitic(table, i) else ' ' + str(word).strip()
        ids += tokenizer.encode(text, add_special_tokens=False)
        stop.append(len(ids))
        if i + 1 == len(sentence) or (sentence[i + 1] != sentence[i] and not is_clitic(table, i + 1)):
            ids += tokenizer.encode('.', add_special_tokens=False)
    return ids, start, stop


def log_probabilities(ids: list[int], needed: set[int], model, window: int):
    """GPT-2's log-probabilities of the next token at each position in `needed` (position q predicts ids[q + 1]),
    from overlapping windows so that every position has at least window/2 tokens of context (or all before it).
    Yields (q, log-probability vector), q in increasing order."""
    import torch
    half = window // 2
    s = 0
    while True:
        chunk = torch.tensor([ids[s:s + window]])
        own = range(s if s == 0 else s + window - half, min(s + window, len(ids)))
        wanted = [q for q in own if q in needed]
        if wanted:
            with torch.no_grad():
                logits = model(chunk).logits[0]
            logp = torch.log_softmax(logits.double(), dim=-1)
            for q in wanted:
                yield q, logp[q - s].numpy()
        if s + window >= len(ids):
            break
        s += half


def make_cohort() -> None:
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    word_table, phonemes = aligned()
    table = words()
    assert list(word_table['row']) == list(table['row'])
    by_row = {row: tuple(g['phone']) for row, g in phonemes.groupby('row', sort=False)}
    rows = list(table['row'])
    # each spoken word: its spelling ("i'll" for a contraction), its phonemes, and the rows they belong to
    units = []
    for positions in spoken_words(table):
        word = "'".join(spelling(table['Word'].iat[i]) for i in positions)
        phones = [(rows[i], ph) for i in positions for ph in by_row.get(rows[i], ())]
        if word.strip("'") and phones:
            units.append((positions[0], word, phones))
    story = {}
    for _, word, phones in units:
        story.setdefault(word, set()).add(tuple(ph for _, ph in phones))
    lexicon = Lexicon(read_dictionary(mfa_dictionary()), story)

    tokenizer = AutoTokenizer.from_pretrained(P.COHORT_LM)
    model = AutoModelForCausalLM.from_pretrained(P.COHORT_LM).eval()
    first_token = lexicon.first_token_map(tokenizer)
    ids, start, stop = story_tokens(table, tokenizer)
    needed = {q for a, b in zip(start, stop) for q in range(a - 1, b - 1)}
    owner = {start[i] - 1: (i, word, phones) for i, word, phones in units}  # predicts a spoken word's first token
    lm_surprisal = np.zeros(len(table))
    word_position = {q: i for i, (a, b) in enumerate(zip(start, stop)) for q in range(a - 1, b - 1)}
    per_phoneme = {}  # (row, position in the row's word) -> (surprisal, entropy)
    approx_surprisal = {}  # row of a spoken word's first piece -> -log2 p(word) of the first-token approximation
    for q, logp in log_probabilities(ids, needed, model, P.COHORT_LM_CONTEXT):
        lm_surprisal[word_position[q]] -= logp[ids[q + 1]] / np.log(2)
        if q not in owner:
            continue
        i, word, phones = owner[q]
        pron = tuple(ph for _, ph in phones)
        p_word = first_token.dot(np.exp(logp))  # p(word | context) for every lexicon word (not normalised)
        p = p_word[lexicon.entry_word] / lexicon.n_prons[lexicon.entry_word]
        cum_p = np.concatenate([[0], np.cumsum(p)])
        with np.errstate(divide='ignore', invalid='ignore'):
            plogp = np.where(p > 0, p * np.log2(p), 0)
        cum_plogp = np.concatenate([[0], np.cumsum(plogp)])
        ranges = lexicon.ranges(pron)
        sums = [cum_p[b] - cum_p[a] for a, b in ranges]
        entropy = [max(0.0, np.log2(s) - (cum_plogp[b] - cum_plogp[a]) / s) for s, (a, b) in zip(sums[1:], ranges[1:])]
        surprisal = [-np.log2(b / a) for a, b in zip(sums, sums[1:])]
        count = {}
        for (row, _), su, en in zip(phones, surprisal, entropy):
            count[row] = count.get(row, 0) + 1
            per_phoneme[row, count[row]] = (su, en)
        own = np.flatnonzero(lexicon.entry_word == lexicon.index[word])
        approx_surprisal[rows[i]] = -np.log2(p[own].sum() / sums[0])
        if len(approx_surprisal) % 500 == 0:
            print(f"{len(approx_surprisal)} words done", flush=True)

    phonemes['surprisal'] = [per_phoneme[r, k][0] for r, k in zip(phonemes['row'], phonemes['position'])]
    phonemes['entropy'] = [per_phoneme[r, k][1] for r, k in zip(phonemes['row'], phonemes['position'])]
    word_table['lm_surprisal'] = lm_surprisal
    word_table['cohort_surprisal'] = [approx_surprisal.get(r, np.nan) for r in word_table['row']]
    word_table['ngram_surprisal'] = table['NGRAM'].to_numpy()
    word_table['contraction_piece'] = [is_clitic(table, i) for i in range(len(table))]
    n_contractions = int(word_table['contraction_piece'].sum())
    measures = approx_surprisal
    phonemes.to_csv(COHORT_TABLE, index=False)
    word_table.to_csv(WORD_TABLE, index=False)
    print(f"{len(phonemes)} phonemes of {len(measures)} spoken words ({n_contractions} contractions written as one "
          f"word) -> {COHORT_TABLE}")
    check()


def check() -> None:
    "How well MFA's word onsets agree with the word table's, and the first-token approximation with exact GPT-2"
    import pandas as pd
    w = pd.read_csv(WORD_TABLE)
    ph = pd.read_csv(COHORT_TABLE)
    diff = (w['mfa_onset'] - w['onset']).abs() * 1000
    print(f"words: {len(w)}; aligned with phonemes: {int((w['n_phones'] > 0).sum())}; "
          f"without phonemes (left out of the cohort predictors): {int((w['n_phones'] == 0).sum())}")
    print(f"word onsets, MFA vs. the word table: median difference {diff.median():.0f} ms, "
          f"90% within {diff.quantile(0.9):.0f} ms, largest {diff.max():.0f} ms")
    ok = w[['lm_surprisal', 'cohort_surprisal', 'ngram_surprisal']].dropna()  # first piece of each spoken word
    r_lm = np.corrcoef(ok['lm_surprisal'], ok['cohort_surprisal'])[0, 1]
    r_ng = np.corrcoef(ok['lm_surprisal'], ok['ngram_surprisal'])[0, 1]
    print(f"word surprisal: first-token approximation vs. exact GPT-2 r = {r_lm:.2f}; "
          f"exact GPT-2 vs. the table's n-gram r = {r_ng:.2f} ({len(ok)} words)")
    print(f"phonemes: {len(ph)}; surprisal mean {ph['surprisal'].mean():.2f} bits "
          f"(first phoneme {ph.loc[ph.position == 1, 'surprisal'].mean():.2f}); "
          f"cohort entropy mean {ph['entropy'].mean():.2f} bits")


def report() -> None:
    """check(), plus how GPT-2 surprisal relates to the dataset's surprisal columns and word frequency, and the words
    whose MFA onset is more than 100 ms from the word table's"""
    import pandas as pd
    pd.set_option('display.width', 200, 'display.max_columns', 20)
    check()
    w = pd.read_csv(WORD_TABLE).join(alice.word_table()[['RNN', 'CFG', 'LogFreq']], on='row')
    columns = ['lm_surprisal', 'cohort_surprisal', 'ngram_surprisal', 'RNN', 'CFG', 'LogFreq']
    print("\nCorrelations (lm_surprisal: GPT-2, used for word-surprisal; cohort_surprisal: the first-token "
          "approximation; ngram_surprisal, RNN, CFG: the dataset's columns; LogFreq: word frequency)")
    print(w[columns].corr().round(2).to_string())
    diff = (w['mfa_onset'] - w['onset']).abs()
    far = w.assign(diff_ms=(diff * 1000).round())[diff > 0.1]
    print(f"\n{len(far)} words with MFA and the word table more than 100 ms apart:")
    print(far[['segment', 'word', 'onset', 'mfa_onset', 'diff_ms']].to_string(index=False))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if command == 'paths':
        print(CORPUS_DIR, MFA_DIR)
    else:
        {'corpus': make_corpus, 'cohort': make_cohort, 'check': check, 'report': report}[command]()
