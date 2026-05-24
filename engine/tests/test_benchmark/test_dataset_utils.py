import importlib.util
import json
import os
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODULE_PATH = os.path.join(REPO_ROOT, 'benchmark', 'dataset_utils.py')

_SPEC = importlib.util.spec_from_file_location('benchmark_dataset_utils', MODULE_PATH)
dataset_utils = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault('benchmark_dataset_utils', dataset_utils)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(dataset_utils)


class CharTokenizer:

    def encode(self, text, add_special_tokens=True):
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        del skip_special_tokens
        del clean_up_tokenization_spaces
        return ''.join(chr(token_id) for token_id in token_ids)


def _write_sharegpt_dataset(tmp_path, rows):
    dataset_path = tmp_path / 'sharegpt.json'
    dataset_path.write_text(json.dumps(rows), encoding='utf-8')
    return str(dataset_path)


def _write_lmsys_dataset(tmp_path, rows):
    dataset_path = tmp_path / 'lmsys.json'
    dataset_path.write_text(json.dumps(rows), encoding='utf-8')
    return str(dataset_path)


def test_fixed_length_sampling_truncates_and_stamps_output_len(tmp_path):
    dataset_path = _write_sharegpt_dataset(tmp_path, [{
        'conversations': [
            {
                'from': 'human',
                'value': 'abcdefghij',
            },
            {
                'from': 'gpt',
                'value': 'reply-one',
            },
        ],
    }])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='sharegpt',
        fixed_input_len=6,
        fixed_output_len=9,
    )

    assert requests == [('abcdef', 6, 9)]


def test_fixed_length_sampling_repeats_in_dataset_order(tmp_path, capsys):
    dataset_path = _write_sharegpt_dataset(tmp_path, [
        {
            'conversations': [
                {
                    'from': 'human',
                    'value': 'abcdefghij',
                },
                {
                    'from': 'gpt',
                    'value': 'reply-one',
                },
            ],
        },
        {
            'conversations': [
                {
                    'from': 'human',
                    'value': 'uvwxyz',
                },
                {
                    'from': 'gpt',
                    'value': 'reply-two',
                },
            ],
        },
    ])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=5,
        tokenizer=CharTokenizer(),
        dataset_format='sharegpt',
        fixed_input_len=6,
        fixed_output_len=4,
    )

    assert requests == [
        ('abcdef', 6, 4),
        ('uvwxyz', 6, 4),
        ('abcdef', 6, 4),
        ('uvwxyz', 6, 4),
        ('abcdef', 6, 4),
    ]
    assert 'Only found 2 eligible requests; repeating them in order to reach 5.' in capsys.readouterr().out


def test_fixed_length_sampling_returns_empty_when_no_prompt_is_long_enough(tmp_path):
    dataset_path = _write_sharegpt_dataset(tmp_path, [{
        'conversations': [
            {
                'from': 'human',
                'value': 'abc',
            },
            {
                'from': 'gpt',
                'value': 'reply',
            },
        ],
    }])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=3,
        tokenizer=CharTokenizer(),
        dataset_format='sharegpt',
        fixed_input_len=4,
        fixed_output_len=7,
    )

    assert requests == []


def test_legacy_sampling_path_is_unchanged_without_fixed_lengths(tmp_path):
    dataset_path = _write_sharegpt_dataset(tmp_path, [{
        'conversations': [
            {
                'from': 'human',
                'value': 'abcdefghij',
            },
            {
                'from': 'gpt',
                'value': 'reply-one',
            },
        ],
    }])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='sharegpt',
    )

    assert requests == [('abcdefghij', 10, None)]


def test_sampling_skips_requests_longer_than_max_input_len(tmp_path):
    dataset_path = _write_sharegpt_dataset(tmp_path, [
        {
            'conversations': [
                {
                    'from': 'human',
                    'value': 'a' * 9000,
                },
                {
                    'from': 'gpt',
                    'value': 'reply-one',
                },
            ],
        },
        {
            'conversations': [
                {
                    'from': 'human',
                    'value': 'short prompt',
                },
                {
                    'from': 'gpt',
                    'value': 'reply-two',
                },
            ],
        },
    ])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='sharegpt',
        max_input_len=8192,
    )

    assert requests == [('short prompt', 12, None)]


def test_sampling_supports_lmsys_conversation_rows(tmp_path):
    dataset_path = _write_lmsys_dataset(tmp_path, [{
        'conversation_id': 'conv-1',
        'model': 'vicuna',
        'conversation': [
            {
                'role': 'user',
                'content': 'Explain FFT in one paragraph.',
            },
            {
                'role': 'assistant',
                'content': 'FFT is an algorithm that computes the discrete Fourier transform efficiently.',
            },
        ],
    }])

    requests = dataset_utils.sample_requests(
        dataset_path=dataset_path,
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='lmsys',
        include_output_len=True,
    )

    assert requests == [(
        'Explain FFT in one paragraph.',
        len('Explain FFT in one paragraph.'),
        len('FFT is an algorithm that computes the discrete Fourier transform efficiently.'),
    )]


def test_sampling_maps_lmsys_alias_to_hf_dataset(monkeypatch):
    calls = []

    def _fake_iter_pairs_from_hf(dataset_id, split, streaming, seed=None, dataset_format='auto'):
        calls.append({
            'dataset_id': dataset_id,
            'split': split,
            'streaming': streaming,
            'seed': seed,
            'dataset_format': dataset_format,
        })
        return iter([(
            [{'role': 'user', 'content': 'Explain FFT in one paragraph.'}],
            'FFT is an algorithm that computes the discrete Fourier transform efficiently.',
            None,
        )])

    monkeypatch.setattr(dataset_utils, '_iter_pairs_from_hf', _fake_iter_pairs_from_hf)

    requests = dataset_utils.sample_requests(
        dataset_path='lmsys',
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='auto',
        include_output_len=True,
    )

    assert calls == [{
        'dataset_id': 'lmsys/lmsys-chat-1m',
        'split': 'train',
        'streaming': False,
        'seed': None,
        'dataset_format': 'lmsys',
    }]
    assert requests == [(
        'Explain FFT in one paragraph.',
        len('Explain FFT in one paragraph.'),
        len('FFT is an algorithm that computes the discrete Fourier transform efficiently.'),
    )]


def test_sampling_maps_sharegpt_alias_to_hf_dataset(monkeypatch):
    calls = []

    def _fake_iter_pairs_from_hf(dataset_id, split, streaming, seed=None, dataset_format='auto'):
        calls.append({
            'dataset_id': dataset_id,
            'split': split,
            'streaming': streaming,
            'seed': seed,
            'dataset_format': dataset_format,
        })
        return iter([(
            [{'role': 'user', 'content': 'Hello'}],
            'World',
            None,
        )])

    monkeypatch.setattr(dataset_utils, '_iter_pairs_from_hf', _fake_iter_pairs_from_hf)

    requests = dataset_utils.sample_requests(
        dataset_path='sharegpt',
        num_requests=1,
        tokenizer=CharTokenizer(),
        dataset_format='auto',
        include_output_len=True,
    )

    assert calls == [{
        'dataset_id': 'anon8231489123/ShareGPT_Vicuna_unfiltered',
        'split': 'train',
        'streaming': False,
        'seed': None,
        'dataset_format': 'sharegpt',
    }]
    assert requests == [('Hello', len('Hello'), len('World'))]


def test_load_opencompass_dataset_entries_from_dataset_json(tmp_path, monkeypatch):
    dataset_json_path = tmp_path / 'humaneval_gen.json'
    dataset_json_path.write_text(
        json.dumps({
            'dataset': 'humaneval',
            'num_requests': 2,
            'requests': [
                {
                    'origin_prompt': [{
                        'role': 'HUMAN',
                        'prompt': 'alpha',
                    }],
                    'output_lens': {
                        'sdar-8b-lmdeploy': 7,
                        'llada2-mini-lmdeploy': 9,
                    },
                },
                {
                    'origin_prompt': [{
                        'role': 'SYSTEM',
                        'prompt': 'sys',
                    }, {
                        'role': 'HUMAN',
                        'prompt': 'beta',
                    }],
                    'output_lens': {
                        'sdar-8b-lmdeploy': None,
                        'llada2-mini-lmdeploy': 5,
                    },
                },
            ],
        }),
        encoding='utf-8')

    monkeypatch.setattr(
        dataset_utils,
        '_resolve_opencompass_dataset_json_path',
        lambda dataset_name: str(dataset_json_path) if dataset_name == 'humaneval' else None)

    assert dataset_utils._load_opencompass_dataset_entries(
        'humaneval', output_len_model='JetLM/SDAR-8B-Chat-b32') == [
        {
            'messages': [{'role': 'user', 'content': 'alpha'}],
            'output_len': 7,
            'output_len_model': 'sdar-8b-lmdeploy',
        },
        {
            'messages': [
                {'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': 'beta'},
            ],
            'output_len': None,
            'output_len_model': 'sdar-8b-lmdeploy',
        },
    ]


def test_opencompass_sampling_uses_precomputed_output_lengths(monkeypatch):
    expected_prompt = (
        'Read the following function signature and docstring, and fully implement the '
        'function described. Your response should only contain the code for this function.\n\n'
        '\ndef foo(x):\n    """Return x."""\n'
    )

    monkeypatch.setattr(
        dataset_utils,
        '_load_opencompass_dataset_entries',
        lambda dataset_name, output_len_model=None: [{
            'messages': [{'role': 'user', 'content': expected_prompt}],
            'output_len': 23,
            'output_len_model': 'llada2-mini-lmdeploy',
        }])

    requests = dataset_utils.sample_requests(
        dataset_path='humaneval_gen',
        num_requests=1,
        tokenizer=CharTokenizer(),
        output_len_model='inclusionAI/LLaDA2.0-mini',
        include_output_len=True,
    )

    assert requests == [(expected_prompt, len(expected_prompt), 23)]
