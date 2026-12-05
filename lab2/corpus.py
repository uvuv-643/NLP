from collections import defaultdict
from functools import lru_cache
from multiprocessing import get_context
from os import cpu_count

import spacy
from tqdm import tqdm


@lru_cache(maxsize=1)
def load_model():
    return spacy.load("en_core_web_sm", exclude=["ner"])


def subject_actions(sentence):
    for subject in sentence:
        verb = subject.head
        if subject.dep_ == "nsubj" and subject.pos_ in {"NOUN", "PROPN"} and verb.pos_ == "VERB":
            negated = any(child.dep_ == "neg" or child.lemma_ == "never" for child in verb.children)
            yield (subject.lemma_.lower(), verb.lemma_.lower()), negated


class CorpusStats:
    def __init__(self):
        self.pos_counts = defaultdict(int)
        self.pos_examples = defaultdict(list)
        self.pos_by_repo = {}
        self.pairs = {}
        self.first_pairs = []
        self.tree_examples = defaultdict(dict)
        self.sentence_count = 0

    def merge(self, batch):
        self.sentence_count += batch.sentence_count
        for tag, count in batch.pos_counts.items():
            self.pos_counts[tag] += count
            examples = self.pos_examples[tag]
            for word in batch.pos_examples[tag]:
                if len(examples) < 3 and word not in examples:
                    examples.append(word)
        for repo, counts in batch.pos_by_repo.items():
            totals = self.pos_by_repo.setdefault(repo, defaultdict(int))
            for tag, count in counts.items():
                totals[tag] += count
        for pair, (count, negated, source) in batch.pairs.items():
            entry = self.pairs.setdefault(pair, [0, 0, source])
            entry[0] += count
            entry[1] += negated
        self.first_pairs.extend(batch.first_pairs[:10 - len(self.first_pairs)])
        for length, candidates in batch.tree_examples.items():
            examples = self.tree_examples[length]
            for repo, source in candidates.items():
                if len(examples) == 10:
                    break
                examples.setdefault(repo, source)


def analyze_batch(task):
    start, bodies, repos, top_repos = task
    stats = CorpusStats()
    nlp = load_model()
    with nlp.memory_zone():
        unique = dict.fromkeys(bodies)
        docs = dict(zip(unique, nlp.pipe(unique, batch_size=64)))
        for row, (body, repo) in enumerate(zip(bodies, repos), start):
            repo_counts = stats.pos_by_repo.setdefault(repo, defaultdict(int)) if repo in top_repos else None
            for sentence in docs[body].sents:
                stats.sentence_count += 1
                length = 0
                for token in sentence:
                    if token.is_space:
                        continue
                    tag = token.pos_
                    stats.pos_counts[tag] += 1
                    if repo_counts is not None:
                        repo_counts[tag] += 1
                    examples = stats.pos_examples[tag]
                    if len(examples) < 3 and token.text not in examples:
                        examples.append(token.text)
                    if tag not in {"PUNCT", "SYM"}:
                        length += 1
                source = (row, sentence.start_char, sentence.end_char)
                if len(sentence) <= 45 and len(stats.tree_examples[length]) < 10:
                    if (repo not in stats.tree_examples[length] and sentence.text.isprintable()
                            and any(t.dep_ == "nsubj" for t in sentence)
                            and all(len(t.text) <= 28 for t in sentence)):
                        stats.tree_examples[length][repo] = source
                for pair, negated in subject_actions(sentence):
                    counts = stats.pairs.setdefault(pair, [0, 0, source])
                    counts[0] += 1
                    counts[1] += negated
                    if len(stats.first_pairs) < 10:
                        stats.first_pairs.append((row, sentence.text, *pair, "да" if negated else "нет"))
    return len(bodies), stats


def analyze_corpus(issues, workers=10, progress=True):
    batch_size = 256
    top_repos = set(issues["repo"].value_counts().head(5).index)
    tasks = ((i, issues["body"].iloc[i:i + batch_size].tolist(),
              issues["repo"].iloc[i:i + batch_size].tolist(), top_repos)
             for i in range(0, len(issues), batch_size))
    totals = CorpusStats()
    workers = min(workers, cpu_count() or 1, max(1, (len(issues) + batch_size - 1) // batch_size))
    with tqdm(total=len(issues), unit="обр.", desc="Разбор корпуса", mininterval=2, disable=not progress) as bar:
        def collect(results):
            for count, batch in results:
                totals.merge(batch)
                bar.update(count)

        if workers == 1:
            collect(map(analyze_batch, tasks))
        else:
            with get_context("spawn").Pool(workers) as pool:
                collect(pool.imap(analyze_batch, tasks))
    return totals

