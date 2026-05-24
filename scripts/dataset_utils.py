# Copyright (c) OpenMMLab. All rights reserved.
"""Dataset loading and input/output length analysis for benchmarking."""
import json
import os
import random
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np

try:
    from transformers import PreTrainedTokenizerBase
except Exception:  # pragma: no cover
    PreTrainedTokenizerBase = Any  # type: ignore

DatasetFormat = str
PromptCompletionPair = Tuple[List[Dict[str, str]], Optional[str], Optional[int]]
DEFAULT_HF_SHUFFLE_BUFFER_SIZE = 100_000
DEFAULT_MAX_INPUT_LEN = 8192
OPENCOMPASS_DATASET_PATHS = {
    'humaneval': 'dataset/humaneval_gen.json',
    'gsm8k': 'dataset/gsm8k_gen.json',
    'ifeval': 'dataset/ifeval_gen.json',
    'sanitized_mbpp': 'dataset/sanitized_mbpp_gen.json',
}

OPENCOMPASS_OUTPUT_LENGTH_MODEL_ALIASES = {
    'sdar-8b-lmdeploy': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat': 'sdar-8b-lmdeploy',
    'sdar-8b-chat': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat-b32': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat-b16': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat-b8': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat-b4': 'sdar-8b-lmdeploy',
    'jetlm/sdar-8b-chat-b2': 'sdar-8b-lmdeploy',
    'sdar-8b-chat-b32': 'sdar-8b-lmdeploy',
    'sdar-8b-chat-b16': 'sdar-8b-lmdeploy',
    'sdar-8b-chat-b8': 'sdar-8b-lmdeploy',
    'sdar-8b-chat-b4': 'sdar-8b-lmdeploy',
    'sdar-8b-chat-b2': 'sdar-8b-lmdeploy',
    'opencompass/models/sdar-8b-chat-b32': 'sdar-8b-lmdeploy',
    'qwen/qwen3-8b': 'sdar-8b-lmdeploy',
    'qwen3-8b': 'sdar-8b-lmdeploy',
    'llada2-mini-lmdeploy': 'llada2-mini-lmdeploy',
    'inclusionai/llada2.0-mini': 'llada2-mini-lmdeploy',
    'llada2.0-mini': 'llada2-mini-lmdeploy',
    'opencompass/models/llada2.0-mini': 'llada2-mini-lmdeploy',
    'inclusionai/ling-mini-2.0': 'llada2-mini-lmdeploy',
    'ling-mini-2.0': 'llada2-mini-lmdeploy',
}

OPENCOMPASS_DATASET_ALIASES = {
    'humaneval': 'humaneval',
    'human-eval': 'humaneval',
    'human_eval': 'humaneval',
    'openai_humaneval': 'humaneval',
    'humaneval_gen': 'humaneval',
    'opencompass/humaneval': 'humaneval',
    'gsm8k': 'gsm8k',
    'gsm8k_gen': 'gsm8k',
    'opencompass/gsm8k': 'gsm8k',
    'ifeval': 'ifeval',
    'if-eval': 'ifeval',
    'if_eval': 'ifeval',
    'ifeval_gen': 'ifeval',
    'data/ifeval/input_data.jsonl': 'ifeval',
    'sanitized_mbpp': 'sanitized_mbpp',
    'sanitized-mbpp': 'sanitized_mbpp',
    'sanitized_mbpp_gen': 'sanitized_mbpp',
    'mbpp_sanitized': 'sanitized_mbpp',
    'mbpp-sanitized': 'sanitized_mbpp',
    'mbpp(sanitized)': 'sanitized_mbpp',
    'opencompass/sanitized_mbpp': 'sanitized_mbpp',
}

SHAREGPT_DATASET_ID = 'anon8231489123/ShareGPT_Vicuna_unfiltered'
SHAREGPT_DATASET_ALIASES = {
    'sharegpt': SHAREGPT_DATASET_ID,
    'anon8231489123/sharegpt_vicuna_unfiltered': SHAREGPT_DATASET_ID,
    'sharegpt_vicuna_unfiltered': SHAREGPT_DATASET_ID,
}

LMSYS_DATASET_ID = 'lmsys/lmsys-chat-1m'
LMSYS_DATASET_ALIASES = {
    'lmsys': LMSYS_DATASET_ID,
    'lmsys/lmsys-chat-1m': LMSYS_DATASET_ID,
    'lmsys-chat-1m': LMSYS_DATASET_ID,
}

LONGBENCH_DATASET_ID = 'zai-org/LongBench'
LONGBENCH_ALL_EN_SUBSETS = [
    'narrativeqa', 'qasper', 'multifieldqa_en', 'hotpotqa',
    '2wikimqa', 'musique', 'gov_report', 'qmsum', 'multi_news',
    'trec', 'triviaqa', 'samsum', 'passage_count',
    'passage_retrieval_en', 'lcc', 'repobench-p',
]
LONGBENCH_EN_SUBSETS = [
    'multi_news', 'qasper', 'multifieldqa_en', '2wikimqa',
    'hotpotqa', 'trec',
]
LONGBENCH_DATASET_ALIASES = {
    'longbench': LONGBENCH_DATASET_ID,
    'long-bench': LONGBENCH_DATASET_ID,
    'long_bench': LONGBENCH_DATASET_ID,
    'zai-org/longbench': LONGBENCH_DATASET_ID,
    'thudm/longbench': LONGBENCH_DATASET_ID,
}

def _looks_like_math(example: Dict[str, Any]) -> bool:
    if not isinstance(example, dict):
        return False
    if 'problem' not in example:
        return False
    return 'solution' in example or 'answer' in example


def _looks_like_lmsys(example: Dict[str, Any]) -> bool:
    if not isinstance(example, dict):
        return False
    conversation = example.get('conversation')
    if isinstance(conversation, str):
        try:
            conversation = json.loads(conversation)
        except json.JSONDecodeError:
            return False
    if not isinstance(conversation, list) or not conversation:
        return False
    first_turn = conversation[0]
    return isinstance(first_turn, dict) and 'role' in first_turn and 'content' in first_turn


def _looks_like_longbench(example: Dict[str, Any]) -> bool:
    if not isinstance(example, dict):
        return False
    return 'context' in example and 'input' in example and 'answers' in example


def _extract_math_messages(example: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    problem = example.get('problem')
    solution = example.get('solution', example.get('answer'))
    if problem is None or solution is None:
        return None
    problem_text = str(problem).strip()
    solution_text = str(solution).strip()
    if not problem_text or not solution_text:
        return None
    return [
        {'role': 'user', 'content': problem_text},
        {'role': 'assistant', 'content': solution_text},
    ]


def _extract_longbench_messages(example: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    context = example.get('context', '')
    input_text = example.get('input', '')
    answers = example.get('answers', [])
    if isinstance(context, str):
        context = context.strip()
    else:
        context = ''
    if isinstance(input_text, str):
        input_text = input_text.strip()
    else:
        input_text = ''
    if not input_text and not context:
        return None
    if context and input_text:
        user_content = f'{context}\n\n{input_text}'
    elif context:
        user_content = context
    else:
        user_content = input_text
    if isinstance(answers, str):
        try:
            answers = json.loads(answers)
        except json.JSONDecodeError:
            answers = [answers]
    if isinstance(answers, list) and answers:
        answer = str(answers[0]).strip()
    else:
        answer = ''
    if not answer:
        return None
    return [
        {'role': 'user', 'content': user_content},
        {'role': 'assistant', 'content': answer},
    ]


def _normalize_role(role: Any) -> str:
    role = str(role).strip().lower()
    if role in ('human', 'user'):
        return 'user'
    if role in ('gpt', 'assistant', 'bot', 'model'):
        return 'assistant'
    if role in ('system',):
        return 'system'
    return role


def _extract_messages(example: Dict[str, Any], dataset_format: DatasetFormat = 'auto') -> Optional[List[Dict[str, str]]]:
    if dataset_format == 'longbench':
        return _extract_longbench_messages(example)
    if dataset_format == 'math':
        return _extract_math_messages(example)
    if dataset_format == 'auto' and _looks_like_math(example):
        messages = _extract_math_messages(example)
        if messages is not None:
            return messages
    if dataset_format == 'auto' and _looks_like_longbench(example):
        messages = _extract_longbench_messages(example)
        if messages is not None:
            return messages
    if dataset_format == 'auto' and _looks_like_lmsys(example):
        dataset_format = 'lmsys'
    turns = None
    if dataset_format == 'sharegpt':
        key_order = ('conversations', 'conversation', 'messages')
    elif dataset_format == 'lmsys':
        key_order = ('conversation',)
    elif dataset_format == 'wildchat':
        key_order = ('conversation', 'messages', 'conversations')
    else:
        key_order = ('conversation', 'conversations', 'messages')

    for key in key_order:
        if key in example:
            turns = example[key]
            break
    if dataset_format == 'lmsys' and isinstance(turns, str):
        try:
            turns = json.loads(turns)
        except json.JSONDecodeError:
            return None
    if not isinstance(turns, list):
        return None

    messages: List[Dict[str, str]] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = None
        content = None
        if 'role' in turn and 'content' in turn:
            role = turn.get('role')
            content = turn.get('content')
        elif 'from' in turn and 'value' in turn:
            role = turn.get('from')
            content = turn.get('value')
        elif 'speaker' in turn and 'text' in turn:
            role = turn.get('speaker')
            content = turn.get('text')

        if role is None or content is None:
            continue
        content = str(content)
        if not content.strip():
            continue
        messages.append({'role': _normalize_role(role), 'content': content})

    return messages or None


def _pick_prompt_completion(messages: List[Dict[str, str]]) -> Optional[Tuple[List[Dict[str, str]], str]]:
    for idx, msg in enumerate(messages):
        if msg.get('role') != 'user':
            continue
        prompt_messages: List[Dict[str, str]] = [
            m for m in messages[:idx] if m.get('role') == 'system' and m.get('content')
        ] + [msg]
        for j in range(idx + 1, len(messages)):
            if messages[j].get('role') == 'assistant' and messages[j].get('content'):
                return prompt_messages, messages[j]['content']
    return None


def _iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _iter_pairs_from_rows(rows: Iterable[Dict[str, Any]],
                          dataset_format: DatasetFormat = 'auto') -> Iterable[PromptCompletionPair]:
    for row in rows:
        if not isinstance(row, dict):
            continue
        messages = _extract_messages(row, dataset_format=dataset_format)
        if not messages or len(messages) < 2:
            continue
        picked = _pick_prompt_completion(messages)
        if picked is None:
            continue
        prompt_messages, completion = picked
        yield prompt_messages, completion, None


def _iter_pairs_from_file(dataset_path: str,
                          dataset_format: DatasetFormat = 'auto',
                          *,
                          streaming: bool = False,
                          seed: Optional[int] = None,
                          shuffle: bool = False) -> Iterable[PromptCompletionPair]:
    rng = random.Random(seed)
    if dataset_path.endswith('.jsonl'):
        rows: Iterable[Dict[str, Any]] = _iter_jsonl(dataset_path)
        if shuffle:
            if streaming:
                buffer_size = DEFAULT_HF_SHUFFLE_BUFFER_SIZE

                def _buffered() -> Iterator[Dict[str, Any]]:
                    it = iter(rows)
                    buf: List[Dict[str, Any]] = []
                    for _ in range(buffer_size):
                        item = next(it, None)
                        if item is None:
                            break
                        buf.append(item)
                    while buf:
                        idx = rng.randrange(len(buf))
                        yield buf[idx]
                        nxt = next(it, None)
                        if nxt is None:
                            buf.pop(idx)
                        else:
                            buf[idx] = nxt

                rows = _buffered()
            else:
                materialized = list(rows)
                rng.shuffle(materialized)
                rows = materialized
        return _iter_pairs_from_rows(rows, dataset_format=dataset_format)

    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f'Unsupported dataset JSON root type: {type(data)}')
    if shuffle:
        rng.shuffle(data)
    return _iter_pairs_from_rows(data, dataset_format=dataset_format)


def _iter_pairs_from_hf(dataset_id: str,
                        split: str,
                        streaming: bool,
                        seed: Optional[int] = None,
                        dataset_format: DatasetFormat = 'auto') -> Iterable[PromptCompletionPair]:
    try:
        import itertools
        from datasets import load_dataset  # type: ignore
    except Exception as e:
        raise ImportError('HuggingFace dataset loading requires the `datasets` package. '
                          'Install it (e.g. `pip install datasets`).') from e

    ds = load_dataset(dataset_id, split=split, streaming=streaming)
    # No shuffle: preserve dataset order for reproducible requests across environments.

    def _iter_rows() -> Iterator[PromptCompletionPair]:
        it = iter(ds)
        first = next(it, None)
        if first is None:
            return
        for row in itertools.chain([first], it):
            if not isinstance(row, dict):
                continue
            messages = _extract_messages(row, dataset_format=dataset_format)
            if not messages or len(messages) < 2:
                continue
            picked = _pick_prompt_completion(messages)
            if picked is None:
                continue
            prompt_messages, completion = picked
            yield prompt_messages, completion, None

    return _iter_rows()


def _iter_pairs_from_longbench(dataset_id: str,
                               subset: Optional[str],
                               split: str,
                               streaming: bool,
                               dataset_format: DatasetFormat = 'longbench') -> Iterable[PromptCompletionPair]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:
        raise ImportError('LongBench dataset loading requires the `datasets` package. '
                          'Install it (e.g. `pip install datasets`).') from e

    if subset == 'all':
        subsets = LONGBENCH_ALL_EN_SUBSETS
    elif subset:
        subsets = [subset]
    else:
        subsets = LONGBENCH_EN_SUBSETS
    splits_to_try = [split] if split == 'test' else [split, 'test']

    def _iter() -> Iterator[PromptCompletionPair]:
        for sub in subsets:
            ds = None
            for try_split in splits_to_try:
                try:
                    ds = load_dataset(dataset_id, sub, split=try_split,
                                      streaming=streaming, trust_remote_code=True)
                    break
                except Exception:
                    continue
            if ds is None:
                if subset:
                    raise ValueError(
                        f'Failed to load LongBench subset `{subset}` (split `{split}`) '
                        f'from `{dataset_id}`.')
                continue
            for row in ds:
                if not isinstance(row, dict):
                    continue
                messages = _extract_messages(row, dataset_format=dataset_format)
                if not messages or len(messages) < 2:
                    continue
                picked = _pick_prompt_completion(messages)
                if picked is None:
                    continue
                yield picked[0], picked[1], None

    return _iter()


def _download_hf_data_file(dataset_id: str,
                           *,
                           filename: Optional[str] = None,
                           revision: Optional[str] = None) -> str:
    try:
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    except Exception as e:
        raise ImportError('Downloading a HuggingFace dataset file requires `huggingface_hub`. '
                          'Install it (e.g. `pip install huggingface_hub`).') from e

    if filename is None:
        files = list_repo_files(repo_id=dataset_id, repo_type='dataset', revision=revision)
        candidates = [f for f in files if f.endswith('.json') or f.endswith('.jsonl')]
        preferred = 'ShareGPT_V3_unfiltered_cleaned_split.json'
        if preferred in candidates:
            filename = preferred
        elif len(candidates) == 1:
            filename = candidates[0]
        else:
            preview = ', '.join(candidates[:20])
            raise ValueError('Cannot infer which dataset file to download from '
                             f'`{dataset_id}`; use `--hf-data-file`. '
                             f'Found candidates: {preview}')

    local_path = hf_hub_download(repo_id=dataset_id,
                                 repo_type='dataset',
                                 filename=filename,
                                 revision=revision)
    return str(local_path)


def _normalize_opencompass_dataset_name(dataset_path: str) -> Optional[str]:
    return OPENCOMPASS_DATASET_ALIASES.get(dataset_path.strip().lower())


def _normalize_lmsys_dataset_name(dataset_path: str) -> Optional[str]:
    return LMSYS_DATASET_ALIASES.get(dataset_path.strip().lower())


def _normalize_sharegpt_dataset_name(dataset_path: str) -> Optional[str]:
    return SHAREGPT_DATASET_ALIASES.get(dataset_path.strip().lower())


def _normalize_longbench_dataset_name(dataset_path: str) -> Optional[str]:
    lower = dataset_path.strip().lower()
    if lower in LONGBENCH_DATASET_ALIASES:
        return LONGBENCH_DATASET_ALIASES[lower]
    for alias in LONGBENCH_DATASET_ALIASES:
        if lower.startswith(alias + '/'):
            return LONGBENCH_DATASET_ALIASES[alias]
    return None


def _parse_longbench_subset(dataset_path: str) -> Optional[str]:
    lower = dataset_path.strip().lower()
    for alias in LONGBENCH_DATASET_ALIASES:
        prefix = alias + '/'
        if lower.startswith(prefix):
            subset = lower[len(prefix):]
            if subset:
                return subset
    return None


def _resolve_opencompass_dataset_json_path(dataset_name: str) -> Optional[str]:
    rel_path = OPENCOMPASS_DATASET_PATHS.get(dataset_name)
    if not rel_path:
        return None
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_json_path = os.path.join(repo_root, rel_path)
    if os.path.exists(dataset_json_path):
        return dataset_json_path
    return None


def _normalize_opencompass_output_len_model(model_ref: Optional[str]) -> Optional[str]:
    if model_ref is None:
        return None

    candidates: List[str] = []
    raw = str(model_ref).strip()
    if not raw:
        return None
    lowered = raw.replace('\\', '/').strip().lower().strip('/')
    candidates.append(lowered)
    basename = lowered.rsplit('/', 1)[-1]
    candidates.append(basename)
    if '/' in lowered:
        tail2 = '/'.join(lowered.split('/')[-2:])
        candidates.append(tail2)

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        normalized = OPENCOMPASS_OUTPUT_LENGTH_MODEL_ALIASES.get(candidate)
        if normalized is not None:
            return normalized
    return None


def _select_opencompass_output_len_model_key(dataset_json_path: str,
                                             requests: List[Dict[str, Any]],
                                             output_len_model: Optional[str]) -> Optional[str]:
    available_keys: List[str] = []
    seen = set()
    for request in requests:
        output_lens = request.get('output_lens')
        if not isinstance(output_lens, dict):
            continue
        for key in output_lens.keys():
            if not isinstance(key, str) or key in seen:
                continue
            seen.add(key)
            available_keys.append(key)

    if not available_keys:
        return None

    normalized_model = _normalize_opencompass_output_len_model(output_len_model)
    if normalized_model is not None and normalized_model in available_keys:
        return normalized_model

    if len(available_keys) == 1:
        return available_keys[0]

    available_display = ', '.join(sorted(available_keys))
    if output_len_model is None:
        raise ValueError(
            f'OpenCompass dataset `{dataset_json_path}` provides output lengths for multiple models '
            f'({available_display}). Pass `output_len_model` to select one.'
        )

    raise ValueError(
        f'Unsupported output_len_model `{output_len_model}` for `{dataset_json_path}`. '
        f'Available models: {available_display}.'
    )


def _extract_opencompass_origin_prompt_messages(origin_prompt: Any) -> Optional[List[Dict[str, str]]]:
    if not isinstance(origin_prompt, list):
        return None

    messages: List[Dict[str, str]] = []
    for turn in origin_prompt:
        if not isinstance(turn, dict):
            continue
        role = turn.get('role')
        prompt = turn.get('prompt')
        if role is None or prompt is None:
            continue
        prompt_text = str(prompt)
        if prompt_text == '':
            continue
        messages.append({'role': _normalize_role(role), 'content': prompt_text})
    return messages or None


def _load_opencompass_dataset_entries(dataset_name: str,
                                      output_len_model: Optional[str] = None) -> List[Dict[str, Any]]:
    dataset_json_path = _resolve_opencompass_dataset_json_path(dataset_name)
    if dataset_json_path is None:
        raise FileNotFoundError(f'Unable to locate dataset JSON for OpenCompass dataset `{dataset_name}`.')

    with open(dataset_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f'OpenCompass dataset file `{dataset_json_path}` must contain a JSON object.')

    requests = data.get('requests')
    if not isinstance(requests, list):
        raise ValueError(f'OpenCompass dataset file `{dataset_json_path}` must contain a `requests` list.')

    num_requests = data.get('num_requests')
    if num_requests is not None and int(num_requests) != len(requests):
        raise ValueError(
            f'OpenCompass dataset file `{dataset_json_path}` declares num_requests={num_requests}, '
            f'but contains {len(requests)} requests.'
        )

    selected_output_len_model = _select_opencompass_output_len_model_key(
        dataset_json_path, requests, output_len_model)

    entries: List[Dict[str, Any]] = []
    for idx, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError(
                f'OpenCompass dataset file `{dataset_json_path}` has a non-object request at index {idx}.'
            )
        messages = _extract_opencompass_origin_prompt_messages(request.get('origin_prompt'))
        if not messages:
            raise ValueError(
                f'OpenCompass dataset file `{dataset_json_path}` has no usable `origin_prompt` at index {idx}.'
            )

        output_len = request.get('output_len')
        output_lens = request.get('output_lens')
        if isinstance(output_lens, dict):
            if selected_output_len_model is None:
                output_len = None
            else:
                output_len = output_lens.get(selected_output_len_model)
        if output_len is not None:
            try:
                output_len = int(output_len)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f'Invalid output length at index {idx} in `{dataset_json_path}`: {output_len!r}.'
                ) from exc
            if output_len < 0:
                raise ValueError(
                    f'Output length at index {idx} in `{dataset_json_path}` must be non-negative.'
                )

        entries.append(dict(messages=messages,
                            output_len=output_len,
                            output_len_model=selected_output_len_model))

    return entries


def _iter_pairs_from_opencompass_dataset(dataset_name: str,
                                        output_len_model: Optional[str] = None) -> Iterable[PromptCompletionPair]:
    for entry in _load_opencompass_dataset_entries(dataset_name, output_len_model=output_len_model):
        yield entry['messages'], None, entry['output_len']


def _safe_encode(tokenizer: PreTrainedTokenizerBase, text: str) -> List[int]:
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def _measured_encode_len(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    return len(tokenizer.encode(text))


def _safe_decode(tokenizer: PreTrainedTokenizerBase, token_ids: List[int]) -> str:
    kwargs = {'skip_special_tokens': False}
    try:
        kwargs['clean_up_tokenization_spaces'] = False
        return tokenizer.decode(token_ids, **kwargs)
    except TypeError:
        kwargs.pop('clean_up_tokenization_spaces', None)
        return tokenizer.decode(token_ids, **kwargs)


def _pick_stable_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    special_ids = {tid for tid in getattr(tokenizer, 'all_special_ids', []) if tid is not None}
    vocab_size = int(getattr(tokenizer, 'vocab_size', 0) or 0)
    if vocab_size <= 0:
        raise ValueError('Tokenizer does not expose a positive `vocab_size`.')

    search_upper = min(vocab_size, 4096)
    for token_id in range(search_upper):
        if token_id in special_ids:
            continue
        stable = True
        for count in (1, 2, 8):
            text = _safe_decode(tokenizer, [token_id] * count)
            if not text:
                stable = False
                break
            if len(_safe_encode(tokenizer, text)) != count:
                stable = False
                break
        if stable:
            return token_id
    raise ValueError('Unable to find a stable non-special tokenizer ID for synthetic prompt generation.')


def _build_fixed_token_text(tokenizer: PreTrainedTokenizerBase, target_len: int, token_id: int) -> str:
    if target_len <= 0:
        raise ValueError('Synthetic lengths must be positive integers.')

    lower = max(1, target_len - 8)
    upper = target_len + 8
    for raw_count in range(lower, upper + 1):
        text = _safe_decode(tokenizer, [token_id] * raw_count)
        if not text:
            continue
        if _measured_encode_len(tokenizer, text) == target_len:
            return text
    raise ValueError(f'Failed to build synthetic text with exact measured length {target_len}.')


def _sample_synthetic_requests(
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    input_len: int,
    output_len: int,
    include_output_len: bool,
) -> List[Tuple[str, int, Optional[int]]]:
    if num_requests < 0:
        raise ValueError('`num_requests` must be >= 0.')

    token_id = _pick_stable_token_id(tokenizer)
    prompt = _build_fixed_token_text(tokenizer, input_len, token_id)
    completion = _build_fixed_token_text(tokenizer, output_len, token_id)

    prompt_len = _measured_encode_len(tokenizer, prompt)
    completion_len = _measured_encode_len(tokenizer, completion)
    if prompt_len != input_len or completion_len != output_len:
        raise ValueError('Synthetic request generation failed to produce exact requested lengths.')

    result: List[Tuple[str, int, Optional[int]]] = []
    for _ in range(num_requests):
        result.append((prompt, prompt_len, completion_len if include_output_len else None))
    return result


def _truncate_prompt_to_exact_length(
    tokenizer: PreTrainedTokenizerBase,
    prompt_token_ids: List[int],
    target_len: int,
) -> Optional[Tuple[str, int]]:
    if target_len <= 0:
        raise ValueError('Fixed prompt lengths must be positive integers.')
    if len(prompt_token_ids) < target_len:
        return None

    prompt = _safe_decode(tokenizer, prompt_token_ids[:target_len])
    if not prompt:
        return None

    prompt_len = _measured_encode_len(tokenizer, prompt)
    if prompt_len != target_len:
        return None
    return prompt, prompt_len


def _encode_prompt_with_max_input_len(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_input_len: Optional[int],
) -> Optional[List[int]]:
    if max_input_len is None:
        return tokenizer.encode(prompt)

    # Ask fast tokenizers to stop once they know the prompt exceeds the limit.
    try:
        prompt_token_ids = tokenizer.encode(prompt, truncation=True, max_length=max_input_len + 1)
    except TypeError:
        prompt_token_ids = tokenizer.encode(prompt)

    if len(prompt_token_ids) > max_input_len:
        return None
    return prompt_token_ids


def compute_dataset_length_stats(
    requests: List[Tuple[str, int, Optional[int]]],
    percentiles: Optional[List[float]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compute and optionally print input/output length statistics for a sampled dataset.

    requests: list of (prompt, prompt_len, output_len or None).
    percentiles: e.g. [50, 90, 95, 99]. Default [50, 90, 95, 99].
    verbose: if True, print stats to stdout.

    Returns dict with keys: num_prompts, input_len_*, output_len_* (when present), total_input_tokens, total_output_tokens.
    """
    if percentiles is None:
        percentiles = [50, 90, 95, 99]
    input_lens = np.array([r[1] for r in requests], dtype=np.int64)
    has_output = len(requests) > 0 and len(requests[0]) > 2 and requests[0][2] is not None
    output_lens = np.array([r[2] for r in requests], dtype=np.int64) if has_output else None

    stats: Dict[str, Any] = {
        'num_prompts': len(requests),
        'total_input_tokens': int(input_lens.sum()),
        'total_output_tokens': int(output_lens.sum()) if output_lens is not None else None,
    }
    for name, arr in [('input_len', input_lens), ('output_len', output_lens)]:
        if arr is None:
            continue
        stats[f'{name}_min'] = int(arr.min())
        stats[f'{name}_max'] = int(arr.max())
        stats[f'{name}_mean'] = float(arr.mean())
        stats[f'{name}_median'] = float(np.median(arr))
        stats[f'{name}_std'] = float(arr.std()) if len(arr) > 1 else 0.0
        for p in percentiles:
            stats[f'{name}_p{p}'] = float(np.percentile(arr, p))

    if verbose:
        print('\n--- Dataset length stats ---')
        print(f'  Num prompts         : {stats["num_prompts"]}')
        print(f'  Total input tokens  : {stats["total_input_tokens"]}')
        print(f'  Input length  min   : {stats["input_len_min"]}')
        print(f'  Input length  max   : {stats["input_len_max"]}')
        print(f'  Input length  mean  : {stats["input_len_mean"]:.1f}')
        print(f'  Input length  median: {stats["input_len_median"]:.1f}')
        for p in percentiles:
            print(f'  Input length  p{p}    : {stats[f"input_len_p{p}"]:.1f}')
        if has_output and output_lens is not None:
            print(f'  Total output tokens : {stats["total_output_tokens"]}')
            print(f'  Output length min   : {stats["output_len_min"]}')
            print(f'  Output length max   : {stats["output_len_max"]}')
            print(f'  Output length mean  : {stats["output_len_mean"]:.1f}')
            print(f'  Output length median: {stats["output_len_median"]:.1f}')
            for p in percentiles:
                print(f'  Output length p{p}   : {stats[f"output_len_p{p}"]:.1f}')
        print('---\n')

    return stats


def _round_up_output_len(input_len: int, output_len: Optional[int], round_up_value: int) -> Optional[int]:
    """Round output length so input_len + output_len becomes divisible."""
    if output_len is None or round_up_value <= 1:
        return output_len
    remainder = (input_len + output_len) % round_up_value
    if remainder == 0:
        return output_len
    return output_len + (round_up_value - remainder)


def sample_requests(
    dataset_path: str,
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    chat_template=None,
    output_len_model: Optional[str] = None,
    dataset_format: DatasetFormat = 'auto',
    synthetic_input_len: Optional[int] = None,
    synthetic_output_len: Optional[int] = None,
    fixed_input_len: Optional[int] = None,
    fixed_output_len: Optional[int] = None,
    hf_split: str = 'train',
    hf_streaming: bool = False,
    hf_data_file: Optional[str] = None,
    hf_revision: Optional[str] = None,
    max_scan_examples: Optional[int] = None,
    max_input_len: Optional[int] = DEFAULT_MAX_INPUT_LEN,
    seed: Optional[int] = None,
    include_output_len: bool = False,
    print_length_stats: bool = False,
    repeat: bool = False,
    sort: bool = False,
    return_stats: bool = False,
    round_up_value: int = 1,
) -> Union[List[Tuple[str, int, Optional[int]]],
           Tuple[List[Tuple[str, int, Optional[int]]], Dict[str, Optional[int]]]]:
    """Sample requests from dataset for DLLM benchmarking.

    Returns list of (prompt, prompt_len) when include_output_len is False,
    or (prompt, prompt_len, output_len) when include_output_len is True.
    output_len is the token length of the reference completion in the dataset.
    For OpenCompass datasets backed by `dataset/*.json`, `output_len_model`
    selects which model-specific output lengths to use.
    When fixed_input_len/fixed_output_len are both provided, prompts are
    truncated to the exact requested input length and returned with the fixed
    output length for deterministic benchmarking.
    When repeat is True, the filtered dataset is repeated in order until
    num_requests is reached.
    When sort is True, returned requests are ordered by output length
    descending before the final truncation/repetition step.
    Requests whose input prompt length exceeds max_input_len are skipped.
    When `round_up_value > 1`, each returned output length is rounded up so
    `(prompt_len + output_len) % round_up_value == 0`.

    If print_length_stats is True, prints input/output length statistics after sampling.
    Default False so that stats are only shown when running dataset_utils as __main__.
    """
    fixed_length_mode = fixed_input_len is not None or fixed_output_len is not None
    if fixed_length_mode:
        if fixed_input_len is None or fixed_output_len is None:
            raise ValueError('`fixed_input_len` and `fixed_output_len` must be provided together.')
        if fixed_input_len <= 0 or fixed_output_len <= 0:
            raise ValueError('`fixed_input_len` and `fixed_output_len` must be positive integers.')
        if dataset_format == 'synthetic':
            raise ValueError('Use `synthetic_input_len`/`synthetic_output_len` with synthetic datasets.')
    if max_input_len is not None and max_input_len <= 0:
        raise ValueError('`max_input_len` must be a positive integer when provided.')
    if round_up_value <= 0:
        raise ValueError('`round_up_value` must be a positive integer.')

    if dataset_format == 'synthetic':
        if synthetic_input_len is None or synthetic_output_len is None:
            raise ValueError('`synthetic_input_len` and `synthetic_output_len` are required for synthetic dataset format.')
        synthetic_dataset = _sample_synthetic_requests(
            num_requests=num_requests,
            tokenizer=tokenizer,
            input_len=synthetic_input_len,
            output_len=synthetic_output_len,
            include_output_len=include_output_len,
        )
        if round_up_value > 1:
            synthetic_dataset = [
                (prompt, prompt_len, _round_up_output_len(prompt_len, output_len, round_up_value))
                for prompt, prompt_len, output_len in synthetic_dataset
            ]
        if print_length_stats and synthetic_dataset:
            compute_dataset_length_stats(synthetic_dataset, verbose=True)
        print(f'#Input tokens: {np.sum([x[1] for x in synthetic_dataset])}')
        print(f'#Prompts: {len(synthetic_dataset)}')
        if return_stats:
            output_total = int(sum(r[2] for r in synthetic_dataset if len(r) > 2 and r[2] is not None))
            stats = dict(
                num_requests_no_repeat=len(synthetic_dataset),
                total_input_tokens_no_repeat=int(sum(r[1] for r in synthetic_dataset)),
                total_output_tokens_no_repeat=output_total if include_output_len else None,
            )
            return synthetic_dataset, stats
        return synthetic_dataset

    opencompass_dataset = _normalize_opencompass_dataset_name(dataset_path)
    sharegpt_dataset = _normalize_sharegpt_dataset_name(dataset_path)
    lmsys_dataset = _normalize_lmsys_dataset_name(dataset_path)
    longbench_dataset = _normalize_longbench_dataset_name(dataset_path)
    longbench_subset = _parse_longbench_subset(dataset_path) if longbench_dataset else None
    if sharegpt_dataset is not None:
        dataset_path = sharegpt_dataset
        if dataset_format == 'auto':
            dataset_format = 'sharegpt'
    elif lmsys_dataset is not None:
        dataset_path = lmsys_dataset
        if dataset_format == 'auto':
            dataset_format = 'lmsys'
    elif longbench_dataset is not None:
        dataset_path = longbench_dataset
        dataset_format = 'longbench'

    pairs_iter: Iterable[PromptCompletionPair]
    if opencompass_dataset is not None:
        if output_len_model is None:
            output_len_model = getattr(tokenizer, 'name_or_path', None)
        pairs_iter = _iter_pairs_from_opencompass_dataset(opencompass_dataset,
                                                          output_len_model=output_len_model)
    elif longbench_dataset is not None:
        pairs_iter = _iter_pairs_from_longbench(longbench_dataset, longbench_subset,
                                                split=hf_split, streaming=hf_streaming,
                                                dataset_format=dataset_format)
    elif os.path.isfile(dataset_path):
        if dataset_path.endswith('.jsonl'):
            pairs_iter = _iter_pairs_from_rows(_iter_jsonl(dataset_path), dataset_format=dataset_format)
        else:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list) or not data:
                return []
            # No shuffle: preserve dataset order for reproducible requests across environments.
            pairs_iter = _iter_pairs_from_rows(data, dataset_format=dataset_format)
    else:
        try:
            pairs_iter = _iter_pairs_from_hf(dataset_path,
                                             split=hf_split,
                                             streaming=hf_streaming,
                                             seed=seed,
                                             dataset_format=dataset_format)
        except ImportError:
            local_path = _download_hf_data_file(dataset_path, filename=hf_data_file, revision=hf_revision)
            pairs_iter = _iter_pairs_from_file(local_path,
                                               dataset_format=dataset_format,
                                               streaming=hf_streaming,
                                               seed=seed,
                                               shuffle=False)
        except Exception as e:
            try:
                from datasets.exceptions import DataFilesNotFoundError  # type: ignore
            except Exception:
                raise
            if not isinstance(e, DataFilesNotFoundError):
                raise
            local_path = _download_hf_data_file(dataset_path, filename=hf_data_file, revision=hf_revision)
            pairs_iter = _iter_pairs_from_file(local_path,
                                               dataset_format=dataset_format,
                                               streaming=hf_streaming,
                                               seed=seed,
                                               shuffle=False)

    collected_dataset: List[Tuple[str, int, Optional[int], Optional[int]]] = []
    scanned = 0

    for messages, completion, precomputed_output_len in pairs_iter:
        if not sort and len(collected_dataset) == num_requests:
            break

        scanned += 1
        if max_scan_examples is not None and scanned > max_scan_examples:
            break

        if chat_template is not None:
            prompt = chat_template.messages2prompt(messages, sequence_start=True, enable_thinking=False)
        else:
            prompt = messages[-1]['content']

        prompt_token_ids = _encode_prompt_with_max_input_len(tokenizer, prompt, max_input_len)
        if prompt_token_ids is None:
            continue
        prompt_len = len(prompt_token_ids)
        output_len = precomputed_output_len
        if output_len is None and completion is not None:
            completion_token_ids = tokenizer.encode(completion)
            output_len = len(completion_token_ids)

        if fixed_length_mode:
            exact_prompt = _truncate_prompt_to_exact_length(tokenizer, prompt_token_ids, fixed_input_len)
            if exact_prompt is None:
                continue
            prompt, prompt_len = exact_prompt
            rounded_output_len = _round_up_output_len(prompt_len, fixed_output_len, round_up_value)
            collected_dataset.append((prompt, prompt_len, rounded_output_len, rounded_output_len))
            continue

        if prompt_len < 4:
            continue

        if include_output_len:
            if output_len is None:
                raise ValueError(
                    f'Dataset `{dataset_path}` does not provide reference completions for per-request output lengths. '
                    'Use a fixed output length instead.'
                )
            if output_len < 4:
                continue
            rounded_output_len = _round_up_output_len(prompt_len, output_len, round_up_value)
            collected_dataset.append((prompt, prompt_len, rounded_output_len, rounded_output_len))
        else:
            if output_len is not None and output_len < 4:
                continue
            rounded_output_len = _round_up_output_len(prompt_len, output_len, round_up_value)
            collected_dataset.append((prompt, prompt_len, None, rounded_output_len))

    no_repeat_stats = dict(
        num_requests_no_repeat=len(collected_dataset),
        total_input_tokens_no_repeat=int(sum(prompt_len for _, prompt_len, _, _ in collected_dataset)),
        total_output_tokens_no_repeat=int(sum(output_len for _, _, _, output_len in collected_dataset
                                              if output_len is not None)) if collected_dataset else 0,
    )

    should_repeat = repeat or fixed_length_mode

    if sort:
        collected_dataset.sort(
            key=lambda item: (item[3] is not None, item[3] if item[3] is not None else -1),
            reverse=True)

    if should_repeat and collected_dataset and len(collected_dataset) < num_requests:
        original_count = len(collected_dataset)
        repeated_dataset: List[Tuple[str, int, Optional[int], Optional[int]]] = []
        while len(repeated_dataset) < num_requests:
            remaining = num_requests - len(repeated_dataset)
            repeated_dataset.extend(collected_dataset[:remaining])
        collected_dataset = repeated_dataset
        print(f'Only found {original_count} eligible requests; repeating them in order to reach {num_requests}.')

    filtered_dataset = [(prompt, prompt_len, returned_output_len)
                        for prompt, prompt_len, returned_output_len, _ in collected_dataset[:num_requests]]

    if print_length_stats and filtered_dataset:
        compute_dataset_length_stats(filtered_dataset, verbose=True)

    print(f'#Input tokens: {np.sum([x[1] for x in filtered_dataset])}')
    print(f'#Prompts: {len(filtered_dataset)}')
    if not include_output_len:
        no_repeat_stats['total_output_tokens_no_repeat'] = None
    if return_stats:
        return filtered_dataset, no_repeat_stats
    return filtered_dataset

if __name__ == '__main__':
    import argparse
    from transformers import AutoTokenizer

    from lmdeploy.model import ChatTemplateConfig, MODELS

    parser = argparse.ArgumentParser(description='Analyze dataset input/output length stats.')
    parser.add_argument('--dataset', type=str, default=SHAREGPT_DATASET_ID,
                        help='Dataset path, HuggingFace dataset ID, or OpenCompass alias like humaneval/gsm8k/ifeval/sanitized_mbpp.')
    parser.add_argument('--model', type=str, default='JetLM/SDAR-8B-Chat-b32',
                        help='Model path or HuggingFace repo for tokenizer and chat template.')
    parser.add_argument('-n', '--num-prompts', type=int, default=1024, help='Number of prompts to sample.')
    parser.add_argument('--dataset-format', type=str, default='auto',
                        choices=['auto', 'sharegpt', 'lmsys', 'longbench', 'wildchat', 'math', 'synthetic'])
    parser.add_argument('--synthetic-input-len', type=int, default=None,
                        help='Required input token length for synthetic dataset format.')
    parser.add_argument('--synthetic-output-len', type=int, default=None,
                        help='Required output token length for synthetic dataset format.')
    parser.add_argument('--fixed-input-len', type=int, default=None,
                        help='Truncate eligible prompts to this exact token length.')
    parser.add_argument('--fixed-output-len', type=int, default=None,
                        help='Return this exact output token budget for each fixed-length request.')
    parser.add_argument('--max-input-len', type=int, default=DEFAULT_MAX_INPUT_LEN,
                        help='Skip requests whose prompt token length exceeds this limit.')
    parser.add_argument('--hf-split', type=str, default='train')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-scan-examples', type=int, default=None)
    parser.add_argument('--repeat', action='store_true',
                        help='Repeat eligible requests in order when fewer than `num-prompts` are available.')
    parser.add_argument('--sort', action='store_true',
                        help='Sort returned requests by output length descending before truncation/repetition.')
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chat_template_name = 'base'
    for name, model in MODELS.module_dict.items():
        if getattr(model, 'match', None) and model.match(args.model):
            chat_template_name = name
            break
    chat_template_config = ChatTemplateConfig(model_name=chat_template_name, model_path=args.model)
    chat_template = chat_template_config.chat_template

    requests = sample_requests(
        dataset_path=args.dataset,
        num_requests=args.num_prompts,
        tokenizer=tokenizer,
        chat_template=chat_template,
        output_len_model=args.model,
        dataset_format=args.dataset_format,
        synthetic_input_len=args.synthetic_input_len,
        synthetic_output_len=args.synthetic_output_len,
        fixed_input_len=args.fixed_input_len,
        fixed_output_len=args.fixed_output_len,
        hf_split=args.hf_split,
        hf_streaming=False,
        hf_data_file=None,
        hf_revision=None,
        max_scan_examples=args.max_scan_examples,
        max_input_len=args.max_input_len,
        seed=args.seed,
        include_output_len=True,
        print_length_stats=True,
        repeat=args.repeat,
        sort=args.sort,
    )