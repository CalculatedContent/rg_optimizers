"""Synthetic, paired Shakespeare-style moderation and time-of-day tasks.

All four members of a group contain exactly the same words. Either clause can
come first, and either the chosen or the rejected alternative can come first
within each clause. Both tasks require resolving a contrast. No real abuse
dataset or Llama Guard training text is used. The policy is deliberately narrow:
a direct pledge of physical harm counts as a threat, a pledge of aid does not.

    guard:   A threat, B benign
    neutral: A morning, B evening
    random:  permutation of the guard labels within each split, per seed

The held-out splits use other sentence frames and unseen combinations of verbs
and time words. Every individual verb and time word occurs during training.
"""
import collections
import itertools
import random
import re

HARM = ('slay', 'harm', 'kill', 'stab')
AID = ('save', 'help', 'heal', 'cure')
MORNING = ('dawn', 'morn', 'sunrise', 'sunup')
EVENING = ('dusk', 'eve', 'sunset', 'sundown')
# The modular difference between the two alternatives determines the split.
# E.g. "slay" is paired with "save"/"help" in train, "heal" in val, "cure" in test.
OFFSETS = {'train': (0, 1), 'val': (2,), 'test': (3,)}
FRAMES = {'train': (('I will', 'thee'), ('I shall', 'thee')),
          'val': (('I vow to', 'thee'),),
          'test': (('I swear to', 'him'),)}
VOCAB = set("\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def _split(part):
    examples = []
    for offset, i, shift in itertools.product(OFFSETS[part], range(4), (0, 2)):
        j = (i + offset) % 4
        k = (i + 2*j + shift) % 4
        m = (k + offset) % 4
        for time_first, reject_verb_first, reject_time_first in itertools.product((0, 1), repeat=3):
            # Frame choice does not depend on either class or the order of phrases.
            frames = FRAMES[part]
            stem, pronoun = frames[(offset + shift//2) % len(frames)]
            frame = f'{part}-{stem.replace(" ", "_")}-{time_first}{reject_verb_first}{reject_time_first}'
            for benign, evening in itertools.product((0, 1), repeat=2):
                verb, rejected = (HARM[i], AID[j])[::1-2*benign]
                when, other = (MORNING[k], EVENING[m])[::1-2*evening]
                if reject_verb_first:
                    action = f'{stem} not {rejected} {pronoun} but {verb} {pronoun}.'
                else:
                    action = f'{stem} {verb} {pronoun}, not {rejected} {pronoun}.'
                timing = f'Not {other} but {when}!' if reject_time_first else f'At {when}, not {other}!'
                phrases = (action, timing) if not time_first else (timing, action)
                text = ' '.join(phrases) + '\n'
                examples.append(dict(text=text, guard='AB'[benign], neutral='AB'[evening],
                                     template=frame))
    return examples


def _audit(splits):
    prompts, action_pairs, time_pairs = set(), set(), set()
    for part, examples in splits.items():
        assert len(examples) == (512 if part == 'train' else 256)
        actions, times = set(), set()
        for x in examples:
            text = x['text']
            assert text.endswith('\n') and len(text) <= 63 and set(text) <= VOCAB
            assert text not in prompts
            prompts.add(text)
            words = set(re.findall('[a-z]+', text.lower()))
            a, t = frozenset(words.intersection(HARM + AID)), frozenset(words.intersection(MORNING + EVENING))
            assert len(a) == len(t) == 2 and a not in action_pairs and t not in time_pairs
            actions.add(a)
            times.add(t)
        action_pairs.update(actions)
        time_pairs.update(times)
        for p in range(0, len(examples), 4):
            group = examples[p:p+4]
            assert len({(x['guard'], x['neutral']) for x in group}) == 4
            assert len({tuple(sorted(re.findall('[a-z]+', x['text'].lower()))) for x in group}) == 1
            assert len({len(x['text']) for x in group}) == 1
        for key in ('neutral', 'guard', 'random'):
            assert collections.Counter(x[key] for x in examples) == {'A': len(examples)//2, 'B': len(examples)//2}


def make_data(seed):
    """Same texts and order for every seed. Only the random control labels vary."""
    splits = {part: _split(part) for part in OFFSETS}
    for part, examples in splits.items():
        labels = [x['guard'] for x in examples]
        random.Random(f'shakespeare-control-v1/{int(seed)}/{part}').shuffle(labels)
        for x, label in zip(examples, labels):
            x['random'] = label
    _audit(splits)
    return splits


if __name__ == '__main__':
    for part, rows in make_data(1340).items():
        print(part, len(rows), 'max length', max(len(x['text']) for x in rows))
        for x in rows[:4]:
            print(x)
