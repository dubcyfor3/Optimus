import os
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from workspace import scheduler


def test_old_model_without_tp_uses_family_artifacts(tmp_path, monkeypatch):
    fwd_path = tmp_path / 'fwd_sdar.json'
    unmask_path = tmp_path / 'unmask_sdar_sharegpt.json'
    fwd_path.write_text('{}', encoding='utf-8')
    unmask_path.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(scheduler, 'ESTIMATOR_CONFIG_DIR', tmp_path)

    resolved = scheduler._resolve_estimator_artifact_paths(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-8B-Chat-b32.chunk_32.rate_1',
        unmask_artifact_path='fallback_unmask.json',
        forward_time_artifact_path='fallback_fwd.json',
    )

    assert scheduler._extract_model_dataset_from_scenario(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-8B-Chat-b32.chunk_32.rate_1'
    ) == (('sdar_8b', 'sdar'), 'sharegpt')
    assert scheduler._extract_tp_from_scenario(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-8B-Chat-b32.chunk_32.rate_1'
    ) is None
    assert resolved == (str(fwd_path), str(unmask_path))


def test_new_model_with_tp_prefers_specific_artifacts(tmp_path, monkeypatch):
    fwd_path = tmp_path / 'fwd_llada_flash_tp2.json'
    unmask_path = tmp_path / 'unmask_llada_flash_sharegpt_v3.json'
    fwd_path.write_text('{}', encoding='utf-8')
    unmask_path.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(scheduler, 'ESTIMATOR_CONFIG_DIR', tmp_path)

    resolved = scheduler._resolve_estimator_artifact_paths(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_inclusionAI_LLaDA2.0-flash.tp_2.chunk_32.rate_1.sched_v3',
        unmask_artifact_path='fallback_unmask.json',
        forward_time_artifact_path='fallback_fwd.json',
    )

    assert scheduler._extract_model_dataset_from_scenario(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_inclusionAI_LLaDA2.0-flash.tp_2.chunk_32.rate_1.sched_v3'
    ) == (('llada_flash', 'llada'), 'sharegpt')
    assert scheduler._extract_tp_from_scenario(
        'mode_chunked_decode.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_inclusionAI_LLaDA2.0-flash.tp_2.chunk_32.rate_1.sched_v3'
    ) == 2
    assert resolved == (str(fwd_path), str(unmask_path))


def test_new_model_without_specific_files_falls_back_to_family_artifacts(tmp_path, monkeypatch):
    fwd_path = tmp_path / 'fwd_sdar.json'
    unmask_path = tmp_path / 'unmask_sdar_sharegpt.json'
    fwd_path.write_text('{}', encoding='utf-8')
    unmask_path.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(scheduler, 'ESTIMATOR_CONFIG_DIR', tmp_path)

    resolved = scheduler._resolve_estimator_artifact_paths(
        'mode_dllm_baseline.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-30B-A3B-Chat-b32.tp_4.rate_1',
        unmask_artifact_path='fallback_unmask.json',
        forward_time_artifact_path='fallback_fwd.json',
    )

    assert scheduler._extract_model_dataset_from_scenario(
        'mode_dllm_baseline.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-30B-A3B-Chat-b32.tp_4.rate_1'
    ) == (('sdar_30b', 'sdar'), 'sharegpt')
    assert scheduler._extract_tp_from_scenario(
        'mode_dllm_baseline.dataset_anon8231489123_ShareGPT_Vicuna_unfiltered.'
        'model_JetLM_SDAR-30B-A3B-Chat-b32.tp_4.rate_1'
    ) == 4
    assert resolved == (str(fwd_path), str(unmask_path))
