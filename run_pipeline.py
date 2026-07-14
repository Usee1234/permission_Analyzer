import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from extract_permissions import extract_permissions
from llm_utils import call_llm, parse_json_response
from tools.query_index import load_chroma_client, search_collection, build_query_text

# A basic canonicalization layer for permission names to help unify references across sources.
PERMISSION_ALIASES = {
    'SCHEDULE_EXACT_ALARM': 'USE_EXACT_ALARM',
    'CONTROL_FLASHLIGHT': 'FLASHLIGHT',
    'VIBRATE': 'CONTROL_VIBRATION',
}


def canonicalize_permission_name(name: str) -> str:
    norm = name.strip().upper()
    return PERMISSION_ALIASES.get(norm, norm)


def canonicalize_permissions(names: List[str]) -> List[str]:
    return [canonicalize_permission_name(name) for name in names if name and name.strip()]


def format_retrieval_context(permission_hits: List[Dict], app_hits: List[Dict], max_hits: int = 3) -> str:
    """
    RAG discovery formatter providing clean reference text to the LLM.
    """
    lines: List[str] = ['Retrieved context from the permission reference database and similar app examples:']

    if permission_hits:
        lines.append('Permission guidance:')
        for hit in permission_hits[:max_hits]:
            permission_id = hit.get('id', '<unknown>')
            document = hit.get('document', '') or hit.get('metadata', {}).get('description', '')
            lines.append(f'- Permission reference: {permission_id}')
            if document:
                lines.append(f'  {document.strip().replace("\n", " ")[:500]}')
    else:
        lines.append('- No permission reference hits were retrieved.')

    if app_hits:
        lines.append('Similar app examples:')
        for hit in app_hits[:max_hits]:
            app_title = hit.get('metadata', {}).get('app_name') or hit.get('id', '<unknown>')
            document = hit.get('document', '')
            lines.append(f'- App example: {app_title}')
            if document:
                lines.append(f'  {document.strip().replace("\n", " ")[:500]}')
    else:
        lines.append('- No similar app examples were retrieved.')

    return '\n'.join(lines)


def build_prompt(
    actual_permissions: List[str],
    app_name: str,
    permission_hits: List[Dict],
    app_hits: List[Dict],
    app_intent: str = '',
    expected_permissions_hint: List[str] | None = None,
) -> str:
    """
    Builds an optimized prompt using direct RAG discoveries (AOSP definitions and app examples)
    while completely omitting broken, sparse category statistics.
    """
    lines = [
        'You are an expert Android OS Security Auditor.',
        'Analyze the requested permissions of the target APK by comparing them against the provided RAG context.',
        '',
        f'Target APK Name: {app_name}',
        f'Requested Permissions: {", ".join(actual_permissions)}',
    ]

    if app_intent:
        lines.append(f'Declared App Intent/Description: {app_intent}')

    # RAG LAYER 1: Genuine Android Documentation Discoveries
    if permission_hits:
        lines.append('\n[RAG Reference] Official Android OS Permission Guidance:')
        for hit in permission_hits[:3]:
            pid = hit.get('id', '')
            doc = (hit.get('document', '') or hit.get('metadata', {}).get('description', '')).strip().replace('\n', ' ')[:250]
            if pid:
                lines.append(f'  - {pid}: {doc}' if doc else f'  - {pid}')

    # RAG LAYER 2: Genuine Similar App Discoveries (Play Store Benchmarks)
    if app_hits:
        lines.append('\n[RAG Reference] Validated Similar Apps in the Ecosystem:')
        for hit in app_hits[:3]:
            meta = hit.get('metadata', {}) or {}
            app_title = meta.get('app_name', '') or hit.get('id', '')
            cat = meta.get('category', '')
            perms_list = meta.get('permissions', [])
            
            if isinstance(perms_list, list):
                perms_str = ', '.join(perms_list[:6])
            else:
                perms_str = ''
                
            if app_title:
                lines.append(f'  - {app_title} (Context: {cat}): Uses permissions [{perms_str}]')

    if expected_permissions_hint:
        lines.append(f'\nDeterministic Clean Baseline: {", ".join(sorted(expected_permissions_hint))}')

    # CRITICAL EVALUATION RULES FOR THE LLM
    lines.extend([
        '',
        'CRITICAL EVALUATION ENGINE RULES:',
        '1. Use only the target APK\'s requested permissions. Do NOT invent or add permissions that are not present in the requested list.',
        '2. Use the provided permission references and similar app examples to judge whether each requested permission is expected for the app intent.',
        '3. If a requested permission is unusual for this app profile and has no strong justification in the RAG context, flag it.',
        '4. If a requested permission is clearly justified by the context, do not flag it even if it looks uncommon.',
        '5. The LLM output should be a verification layer only; it should not override the actual permission set with new permissions.',
        '6. The provided deterministic clean baseline is the preferred expected permission set. Only mark baseline permissions as unexpected if the RAG evidence strongly supports that justification.',
        '7. Your opinion must be derived from the given RAG references and the app intent context, not from external assumptions.',
        '8. If the RAG context is insufficient, state that the opinion is limited by the available evidence.',
        '',
        'Respond ONLY with valid JSON format:',
        '{',
        '  "verdict": "safe" or "suspicious" or "vulnerable",',
        '  "flagged": true/false,',
        '  "confidence": 0.0-1.0,',
        '  "expected_permissions": ["PERMISSION_1", "PERMISSION_2", ...],',
        '  "permission_verdicts": {"PERMISSION_NAME": "expected" or "unexpected"},',
        '  "reasoning": {"PERMISSION_NAME": "Explanation of why this permission is suspicious or acceptable."},',
        '  "opinion": "Brief, human-readable summary of your auditing conclusion."',
        '}'
    ])

    return '\n'.join(lines)


def create_audit_report(app_name: str, apk_path, actual_permissions: List[str], expected_permissions: List[str], llm_response: Dict | None) -> Dict[str, object]:
    canonical_actual = set(canonicalize_permissions(actual_permissions))

    # Clip expected permissions against actual APK permissions to keep the baseline clean
    canonical_expected = set(canonicalize_permissions([perm.upper() for perm in expected_permissions])) & canonical_actual

    unexpected = sorted(canonical_actual - canonical_expected)
    missing = sorted(canonical_expected - canonical_actual)

    # Base structural flag from RAG mapping
    vulnerable_flag = bool(unexpected)

    if not isinstance(llm_response, dict):
        llm_response = {'note': str(llm_response) if llm_response is not None else 'No LLM response.'}

    llm_verdict = str(llm_response.get('verdict', 'safe'))
    llm_flagged = bool(llm_response.get('flagged', False))
    llm_confidence = float(llm_response.get('confidence', 0) or 0)

    # Normalize/repair permission verdicts if the model provided them.
    raw_permission_verdicts = llm_response.get('permission_verdicts', {})
    if not isinstance(raw_permission_verdicts, dict):
        raw_permission_verdicts = {}

    canonical_permission_verdicts: Dict[str, str] = {}
    for perm, verdict in raw_permission_verdicts.items():
        perm_up = canonicalize_permission_name(str(perm))
        canonical_permission_verdicts[perm_up] = str(verdict)

    if not canonical_permission_verdicts:
        for perm in sorted(canonical_actual):
            canonical_permission_verdicts[perm] = 'expected' if perm in canonical_expected else 'unexpected'

    # RAG-only audit result
    rag_flagged = bool(unexpected)
    rag_permission_verdicts = {
        perm: ('expected' if perm in canonical_expected else 'unexpected')
        for perm in sorted(canonical_actual)
    }
    rag_reason = (
        'Unexpected permissions were found in the actual APK permission set.'
        if rag_flagged else
        'APK permissions are aligned with the deterministic RAG-based expected permission profile.'
    )

    # THE SECURITY GATEKEEPER LOGIC:
    if rag_flagged:
        final_flagged = True
    elif llm_flagged and llm_confidence >= 0.8:
        final_flagged = True
    else:
        final_flagged = False

    llm_reasoning = {}
    raw_reasoning = llm_response.get('reasoning', {}) if isinstance(llm_response, dict) else {}
    if not isinstance(raw_reasoning, dict):
        raw_reasoning = {}

    if unexpected:
        for perm in unexpected:
            perm_up = canonicalize_permission_name(perm)
            if perm_up in raw_reasoning:
                llm_reasoning[perm_up] = raw_reasoning[perm_up]
            else:
                llm_reasoning[perm_up] = f"Permission {perm_up} is requested but missing from expected definitions."
    else:
        llm_reasoning = raw_reasoning

    report_opinion = None
    if isinstance(llm_response, dict):
        report_opinion = llm_response.get('opinion')
    if not isinstance(report_opinion, str) or not report_opinion.strip():
        if unexpected:
            report_opinion = (
                f"App requests unexpected permissions: {', '.join(unexpected)}. "
                f"These permissions were not part of the deterministic expected permission set."
            )
        elif missing:
            report_opinion = (
                f"App is missing expected permissions: {', '.join(missing)}. "
                f"This may indicate the app requests fewer permissions than the inferred profile baseline."
            )
        else:
            report_opinion = (
                "App permissions align with the deterministic expected permission profile. "
                "No excessive permissions were detected."
            )

    return {
        "app_name": app_name,
        "apk_path": str(apk_path),
        "actual_permissions": sorted(list(canonical_actual)),
        "rag_expected_permissions": sorted(list(canonical_expected)),
        "rag_expected_permissions_source": (llm_response or {}).get('expected_permissions_source', 'deterministic'),
        "rag_unexpected_permissions": unexpected,
        "rag_missing_permissions": missing,
        "rag_permission_verdicts": rag_permission_verdicts,
        "rag_flagged": rag_flagged,
        "rag_reason": rag_reason,
        "expected_permissions_raw_llm": sorted(expected_permissions),
        "unexpected_permissions": unexpected,
        "missing_permissions": missing,
        "llm_permission_verdicts": canonical_permission_verdicts,
        "reasoning": llm_reasoning,
        "flag_excessive_permissions": rag_flagged,
        "rag_only_flagged": rag_flagged,
        "llm_verdict": llm_verdict,
        "llm_flagged": llm_flagged,
        "final_flagged": final_flagged,
        "llm_confidence": llm_confidence,
        "llm_opinion": report_opinion,
        "llm_response": llm_response,
    }


def infer_expected_permissions_by_similarity(permission_hits: List[Dict]) -> List[str]:
    expected: list[str] = []
    for hit in permission_hits:
        permission_id = hit.get('id') or hit.get('metadata', {}).get('permission', '')
        if not permission_id:
            continue
        permission_id = str(permission_id).strip().upper()
        if permission_id and permission_id not in expected:
            expected.append(permission_id)
    return expected


def infer_expected_permissions_by_app_examples(app_hits: List[Dict]) -> List[str]:
    expected: list[str] = []
    for hit in app_hits:
        meta = hit.get('metadata', {}) or {}
        perms_list = meta.get('permissions', []) or []
        if not isinstance(perms_list, list):
            continue
        for perm in perms_list:
            perm_norm = canonicalize_permission_name(str(perm))
            if perm_norm and perm_norm not in expected:
                expected.append(perm_norm)
    return expected


def infer_expected_permissions_by_profile(actual_permissions: List[str]) -> List[str]:
    perms = set(map(str.upper, actual_permissions))
    expected: list[str] = []

    # Flashlight/Torch apps
    if 'FLASHLIGHT' in perms or 'CONTROL_FLASHLIGHT' in perms:
        expected.append('FLASHLIGHT')
        if 'CAMERA' in perms:
            expected.append('CAMERA')
        if 'SCHEDULE_EXACT_ALARM' in perms or 'USE_EXACT_ALARM' in perms:
            expected.append('USE_EXACT_ALARM')
        if 'CONTROL_VIBRATION' in perms or 'VIBRATE' in perms:
            expected.append('CONTROL_VIBRATION')

    # Banking apps - expect INTERNET, GET_ACCOUNTS, READ_SMS (for OTP), USE_BIOMETRIC
    if {'INTERNET', 'GET_ACCOUNTS'} <= perms or (len(perms & {'READ_SMS', 'USE_BIOMETRIC', 'GET_ACCOUNTS'}) >= 2):
        for perm in ['INTERNET', 'GET_ACCOUNTS', 'READ_SMS', 'USE_BIOMETRIC']:
            if perm in perms and perm not in expected:
                expected.append(perm)
        if 'READ_CONTACTS' in perms and 'READ_CONTACTS' not in expected:
            expected.append('READ_CONTACTS')

    # Taxi/Ride-sharing/Maps apps - expect fine/coarse location, internet, phone state
    if {'ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION', 'INTERNET'} & perms or (len(perms & {'ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION'}) >= 1 and 'INTERNET' in perms):
        for perm in ['ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION', 'INTERNET', 'CALL_PHONE', 'READ_PHONE_STATE']:
            if perm in perms and perm not in expected:
                expected.append(perm)
        if 'RECORD_AUDIO' in perms and 'RECORD_AUDIO' not in expected:
            expected.append('RECORD_AUDIO')

    # Food delivery apps - expect location, internet, contacts, phone
    if {'ACCESS_FINE_LOCATION', 'INTERNET', 'READ_CONTACTS'} <= perms or (len(perms & {'ACCESS_FINE_LOCATION', 'INTERNET'}) >= 2):
        for perm in ['ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION', 'INTERNET', 'READ_CONTACTS', 'CALL_PHONE']:
            if perm in perms and perm not in expected:
                expected.append(perm)

    # Infotainment/Audio/Streaming apps - expect bluetooth, internet, audio, location
    if {'BLUETOOTH', 'INTERNET'} <= perms or {'RECORD_AUDIO', 'INTERNET'} <= perms:
        for perm in ['BLUETOOTH', 'INTERNET', 'RECORD_AUDIO', 'ACCESS_COARSE_LOCATION', 'ACCESS_FINE_LOCATION', 'WAKE_LOCK']:
            if perm in perms and perm not in expected:
                expected.append(perm)
        if 'READ_PHONE_STATE' in perms and 'READ_PHONE_STATE' not in expected:
            expected.append('READ_PHONE_STATE')

    return expected


def build_app_intent_hint(actual_permissions: List[str], app_name: str) -> str:
    perms = set(map(str.upper, actual_permissions))
    hints: list[str] = []

    # Flashlight/Torch utility
    if 'FLASHLIGHT' in perms or 'CONTROL_FLASHLIGHT' in perms:
        hints.append('Flashlight/torch utility app with LED control.')
    
    # Banking/Financial app
    elif {'INTERNET', 'GET_ACCOUNTS'} <= perms or (len(perms & {'READ_SMS', 'USE_BIOMETRIC', 'GET_ACCOUNTS'}) >= 2):
        hints.append('Banking or financial app with account access')
        if 'USE_BIOMETRIC' in perms:
            hints.append('and biometric authentication.')
        if 'READ_SMS' in perms:
            hints.append('and SMS/OTP reading capability.')
    
    # Taxi/Ride-sharing/Maps/Navigation app
    elif len(perms & {'ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION'}) >= 1 and 'INTERNET' in perms:
        hints.append('Location-based app (taxi, ride-sharing, or navigation service)')
        if 'CALL_PHONE' in perms:
            hints.append('with calling capability for driver/passenger communication.')
    
    # Food delivery app
    elif len(perms & {'ACCESS_FINE_LOCATION', 'INTERNET', 'READ_CONTACTS'}) >= 2:
        hints.append('Food delivery app with location tracking and contact management.')
    
    # Infotainment/Audio/Streaming app
    elif {'BLUETOOTH', 'INTERNET'} <= perms or {'RECORD_AUDIO', 'INTERNET'} <= perms:
        hints.append('Infotainment or audio/streaming app')
        if 'BLUETOOTH' in perms:
            hints.append('with Bluetooth connectivity for wireless devices.')
        if 'RECORD_AUDIO' in perms:
            hints.append('with audio recording capability.')
    
    # Camera-based apps (photo, video, etc.)
    elif 'CAMERA' in perms:
        hints.append('The app requests camera access, indicating photo/video capture functionality.')

    return ' '.join(hints) if hints else 'Its a General purpose app but keep an eye on it and check it as it can be a malcious app with general permissions.'


def run(apk_path: Path, persist_dir: Path, model: str, top_k: int, output_path: Path, skip_llm: bool, apps_data_path: Path = Path('data/apps_normalized.json')) -> None:
    app_name = apk_path.stem
    actual_permissions = extract_permissions(str(apk_path))
    canonical_permissions = canonicalize_permissions(actual_permissions)
    if not canonical_permissions:
        raise RuntimeError('No permissions found in APK. Did apktool run successfully?')

    # PHASE 1: Vector search for RAG context
    query_text = build_query_text(canonical_permissions, app_name)
    client = load_chroma_client(persist_dir)
    permission_hits = search_collection(client, 'permissions', query_text, top_k)
    app_hits = search_collection(client, 'app_examples', query_text, top_k)

    # PHASE 2: Profile rules and RAG-based expected permission fallback
    app_intent = build_app_intent_hint(canonical_permissions, app_name)
    profile_permissions = infer_expected_permissions_by_profile(canonical_permissions)
    example_permissions = infer_expected_permissions_by_app_examples(app_hits)
    similarity_permissions = infer_expected_permissions_by_similarity(permission_hits)
    llm_response = None

    if profile_permissions:
        expected_permissions = profile_permissions
        expected_source = 'profile_rules'
    elif similarity_permissions:
        expected_permissions = similarity_permissions
        expected_source = 'vector_similarity'
    elif example_permissions:
        expected_permissions = example_permissions
        expected_source = 'app_examples'
    else:
        expected_permissions = canonical_permissions
        expected_source = 'actual_permissions_fallback'

    if skip_llm:
        llm_response = {
            'note': 'LLM skipped.',
            'expected_permissions_source': expected_source,
            'profile_permissions': profile_permissions,
            'app_example_permissions': example_permissions,
            'permission_hits': [hit.get('id') for hit in permission_hits],
        }
    else:
        prompt = build_prompt(canonical_permissions, app_name, permission_hits, app_hits, app_intent, expected_permissions)
        llm_output = call_llm(prompt, model=model, temperature=0.0, max_tokens=4000)
        try:
            parsed = parse_json_response(llm_output)
            if not isinstance(parsed, dict):
                raise ValueError('Parsed LLM output is not a JSON object.')

            llm_response = parsed
            llm_response['expected_permissions_source'] = 'llm'
            llm_response['profile_permissions'] = profile_permissions
            llm_response['app_example_permissions'] = example_permissions
            llm_response['permission_hits'] = [hit.get('id') for hit in permission_hits]

            # Merge: preserve deterministic baseline, but do not let the model invent unrelated permissions.
            merged = list(expected_permissions)
            seen = set(p.upper() for p in merged)
            for p in parsed.get('expected_permissions', []):
                if isinstance(p, str) and p.upper() not in seen and p.upper() in canonical_permissions:
                    merged.append(p.upper())
                    seen.add(p.upper())
            expected_permissions = merged
        except ValueError as exc:
            expected_permissions = expected_permissions or profile_permissions or similarity_permissions or example_permissions or canonical_permissions
            llm_response = {
                'note': 'LLM output could not be parsed; used deterministic fallback.',
                'error': str(exc),
                'expected_permissions_source': expected_source,
                'profile_permissions': profile_permissions,
                'app_example_permissions': example_permissions,
                'llm_raw': llm_output,
            }

        if not expected_permissions:
            expected_permissions = profile_permissions or similarity_permissions or example_permissions or canonical_permissions

    report = create_audit_report(app_name, apk_path, actual_permissions, expected_permissions, llm_response)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print('Audit complete:')
    print(f'  APK: {apk_path}')
    print(f'  Flag excessive permissions: {report["flag_excessive_permissions"]}')
    print(f'  RAG verdict: {report.get("rag_flagged", "N/A")}')
    print(f'  LLM verdict: {report["llm_verdict"]}')
    print(f'  LLM flagged: {report["llm_flagged"]}')
    print(f'  Final flagged: {report["final_flagged"]}')
    print(f'  Opinion: {report["llm_opinion"]}')
    print(f'  Actual permissions: {report["actual_permissions"]}')
    print(f'  RAG expected: {report.get("rag_expected_permissions", [])}')
    print(f'  LLM expected: {report.get("expected_permissions_raw_llm", [])}')
    print(f'  Unexpected: {report.get("rag_unexpected_permissions", [])}')
    print(f'  Missing: {report.get("rag_missing_permissions", [])}')
    print(f'  Report written to: {output_path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the permission auditing pipeline on an APK.')
    parser.add_argument('--apk', required=True, help='Path to the APK file to audit.')
    parser.add_argument('--persist-dir', default='db/chroma', help='Chroma persistence directory.')
    parser.add_argument('--model', default=os.environ.get('OLLAMA_MODEL', 'phi3'), help='LLM model to use for verification.')
    parser.add_argument('--top-k', type=int, default=5, help='Number of reference results to retrieve from the vector index.')
    parser.add_argument('--output', default='audit_report.json', help='Path to write the JSON audit report.')
    parser.add_argument('--skip-llm', action='store_true', help='Skip the LLM call and infer expected permissions from top similarity matches.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(Path(args.apk), Path(args.persist_dir), args.model, args.top_k, Path(args.output), args.skip_llm)