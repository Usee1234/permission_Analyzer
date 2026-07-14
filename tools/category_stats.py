"""
Category-aware permission statistics for anomaly detection.

Computes permission frequency distributions per Play Store category
from the normalized app dataset. Provides deterministic anomaly detection
based on statistical thresholds — no LLM required.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Mapping from human-readable permission names (as stored in apps_normalized.json)
# to short Android permission names (as used in the pipeline).
# This normalizes the Play Store scraped data to match APK-extracted permissions.
READABLE_TO_SHORT = {
    'ADD OR MODIFY CALENDAR EVENTS AND SEND EMAIL TO GUESTS WITHOUT OWNERS\' KNOWLEDGE': 'WRITE_CALENDAR',
    'READ CALENDAR EVENTS PLUS CONFIDENTIAL INFORMATION': 'READ_CALENDAR',
    'READ PHONE STATUS AND IDENTITY': 'READ_PHONE_STATE',
    'MODIFY OR DELETE THE CONTENTS OF YOUR USB STORAGE': 'WRITE_EXTERNAL_STORAGE',
    'READ THE CONTENTS OF YOUR USB STORAGE': 'READ_EXTERNAL_STORAGE',
    'TAKE PICTURES AND VIDEOS': 'CAMERA',
    'RECORD AUDIO': 'RECORD_AUDIO',
    'VIEW WI-FI CONNECTIONS': 'ACCESS_WIFI_STATE',
    'CHANGE NETWORK CONNECTIVITY': 'CHANGE_NETWORK_STATE',
    'CLOSE OTHER APPS': 'KILL_BACKGROUND_PROCESSES',
    'CONTROL FLASHLIGHT': 'FLASHLIGHT',
    'CONTROL VIBRATION': 'VIBRATE',
    'DRAW OVER OTHER APPS': 'SYSTEM_ALERT_WINDOW',
    'FULL NETWORK ACCESS': 'INTERNET',
    'INSTALL SHORTCUTS': 'INSTALL_SHORTCUT',
    'PREVENT DEVICE FROM SLEEPING': 'WAKE_LOCK',
    'REORDER RUNNING APPS': 'REORDER_TASKS',
    'RUN AT STARTUP': 'RECEIVE_BOOT_COMPLETED',
    'UNINSTALL SHORTCUTS': 'UNINSTALL_SHORTCUT',
    'VIEW NETWORK CONNECTIONS': 'ACCESS_NETWORK_STATE',
    'READ HOME SETTINGS AND SHORTCUTS': 'READ_SETTINGS',
    'RECEIVE DATA FROM INTERNET': 'ACCESS_NETWORK_STATE',
    'WRITE HOME SETTINGS AND SHORTCUTS': 'WRITE_SETTINGS',
    'APPROXIMATE LOCATION (NETWORK-BASED)': 'ACCESS_COARSE_LOCATION',
    'PRECISE LOCATION (GPS AND NETWORK-BASED)': 'ACCESS_FINE_LOCATION',
    'ACCESS BLUETOOTH SETTINGS': 'BLUETOOTH_ADMIN',
    'ALLOW WI-FI MULTICAST RECEPTION': 'CHANGE_WIFI_MULTICAST_STATE',
    'CONTROL NEAR FIELD COMMUNICATION': 'NFC',
    'FIND ACCOUNTS ON THE DEVICE': 'GET_ACCOUNTS',
    'READ YOUR CONTACTS': 'READ_CONTACTS',
    'READ YOUR OWN CONTACT CARD': 'READ_CONTACTS',
    'READ YOUR SOCIAL STREAM': 'READ_SOCIAL_STREAM',
    'READ CALL LOG': 'READ_CALL_LOG',
    'WRITE CALL LOG': 'WRITE_CALL_LOG',
    'ADD VOICEMAIL': 'ADD_VOICEMAIL',
    'USE SIP': 'USE_SIP',
    'READ YOUR TASKS': 'READ_TASKS',
    'SEND SMS MESSAGES': 'SEND_SMS',
    'RECEIVE SMS': 'RECEIVE_SMS',
    'READ SMS OR MMS': 'READ_SMS',
    'RECEIVE WAP PUSH': 'RECEIVE_WAP_PUSH',
    'RECEIVE MMS': 'RECEIVE_MMS',
    'READ CELL BROADCAST MESSAGES': 'READ_CELL_BROADCASTS',
    'USE FINGERPRINT HARDWARE': 'USE_FINGERPRINT',
    'USE BIOMETRIC HARDWARE': 'USE_BIOMETRIC',
}

# Additional known aliases that might appear
ADDITIONAL_ALIASES = {
    'BIOMETRIC': 'USE_BIOMETRIC',
    'FINGERPRINT': 'USE_FINGERPRINT',
    'LOCATION': 'ACCESS_FINE_LOCATION',
    'COARSE_LOCATION': 'ACCESS_COARSE_LOCATION',
    'FINE_LOCATION': 'ACCESS_FINE_LOCATION',
    'WIFI': 'ACCESS_WIFI_STATE',
    'BLUETOOTH': 'BLUETOOTH',
    'STORAGE': 'WRITE_EXTERNAL_STORAGE',
    'PHONE': 'READ_PHONE_STATE',
    'SMS': 'READ_SMS',
    'CONTACTS': 'READ_CONTACTS',
    'CALENDAR': 'READ_CALENDAR',
    'MICROPHONE': 'RECORD_AUDIO',
    'NOTIFICATIONS': 'POST_NOTIFICATIONS',
}


def normalize_permission(perm: str) -> str:
    """Normalize a permission name to short Android form."""
    perm_upper = perm.strip().upper()

    # Direct hit in readable-to-short mapping (case-insensitive key check)
    for readable, short in READABLE_TO_SHORT.items():
        if perm_upper == readable.upper():
            return short

    # Check additional aliases
    if perm_upper in ADDITIONAL_ALIASES:
        return ADDITIONAL_ALIASES[perm_upper]

    # Already a short name (e.g., INTERNET, CAMERA) — return as-is
    if not any(c.isspace() for c in perm_upper) and len(perm_upper) < 60:
        return perm_upper

    # Fallback: try fuzzy matching the readable-to-short mapping
    perm_lower = perm_upper.lower()
    for readable, short in READABLE_TO_SHORT.items():
        if perm_lower in readable.lower() or readable.lower() in perm_lower:
            return short

    # Last resort: return original but cleaned
    return perm_upper


class CategoryStats:
    """Computes and stores per-category permission frequency distributions."""

    def __init__(self, apps_data: List[Dict]):
        """
        Build category statistics from normalized app dataset.

        Args:
            apps_data: List of app records from apps_normalized.json.
                       Each record should have 'category' and 'permissions' fields.
        """
        # category -> { permission -> count }
        self._category_perms: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # category -> total app count in that category
        self._category_counts: Dict[str, int] = defaultdict(int)
        # category -> list of (app_id, permissions) for anomaly context
        self._category_apps: Dict[str, List[Tuple[str, List[str]]]] = defaultdict(list)

        self._build_stats(apps_data)

    def _build_stats(self, apps_data: List[Dict]) -> None:
        """Process app records and build frequency distributions."""
        for app in apps_data:
            category = app.get('category', 'Unknown')
            if not category or category == 'Unknown':
                category = 'Uncategorized'

            raw_permissions = app.get('permissions', [])
            # Normalize permissions to short names
            normalized_perms = set()
            for perm in raw_permissions:
                if isinstance(perm, str):
                    short = normalize_permission(perm)
                    if short:
                        normalized_perms.add(short)

            self._category_counts[category] += 1
            for perm in normalized_perms:
                self._category_perms[category][perm] += 1

            self._category_apps[category].append((
                app.get('app_id', 'unknown'),
                list(normalized_perms)
            ))

    @property
    def categories(self) -> List[str]:
        """Return list of all categories with data."""
        return sorted(self._category_counts.keys())

    def app_count(self, category: str) -> int:
        """Return number of apps in a category."""
        return self._category_counts.get(category, 0)

    def get_permission_frequencies(self, category: str) -> Dict[str, float]:
        """
        Get frequency (0.0 to 1.0) of each permission in a category.

        Returns dict mapping permission name -> fraction of apps that request it.
        """
        count = self._category_counts.get(category, 0)
        if count == 0:
            return {}

        return {
            perm: freq / count
            for perm, freq in self._category_perms.get(category, {}).items()
        }

    def get_expected_permissions(
        self,
        category: str,
        threshold: float = 0.1
    ) -> List[str]:
        """
        Get permissions that appear in at least `threshold` fraction of apps.

        Args:
            category: Play Store category name.
            threshold: Minimum frequency (0.0-1.0). Default 0.1 = 10%.

        Returns:
            Sorted list of expected permission names.
        """
        freqs = self.get_permission_frequencies(category)
        return sorted([
            perm for perm, freq in freqs.items()
            if freq >= threshold
        ])

    def find_anomalies(
        self,
        category: str,
        app_permissions: List[str],
        threshold: float = 0.05
    ) -> Dict:
        """
        Detect anomalous permissions for an app in a given category.

        Args:
            category: Play Store category to compare against.
            app_permissions: List of permission names the app requests (short form).
            threshold: Permissions appearing in fewer than this fraction are anomalous.

        Returns:
            Dict with:
                - 'anomalies': List of anomalous permission names.
                - 'rare_permissions': List of [perm, freq_string] pairs.
                - 'anomaly_score': Fraction of permissions that are anomalous (0.0-1.0).
                - 'category_app_count': Number of apps in this category.
                - 'threshold': The threshold used.
                - 'reasoning': Human-readable explanation.
        """
        freqs = self.get_permission_frequencies(category)
        category_count = self._category_counts.get(category, 0)

        anomalies = []
        rare_permissions = []

        for perm in app_permissions:
            perm_upper = perm.upper()
            freq = freqs.get(perm_upper, 0.0)
            freq_pct = round(freq * 100)

            if freq < threshold:
                anomalies.append(perm_upper)
                rare_permissions.append([perm_upper, f'{freq_pct}% of apps'])

        total_perms = len(app_permissions)
        anomaly_score = round(len(anomalies) / total_perms, 2) if total_perms > 0 else 0.0

        if anomalies:
            reasoning = (
                f"{len(anomalies)} of {total_perms} permissions are rare "
                f"in '{category}' category. "
                f"Anomaly score: {anomaly_score}."
            )
        else:
            reasoning = (
                f"All {total_perms} permissions are common in '{category}' category. "
                "No anomalies detected."
            )

        return {
            'category': category,
            'anomalies': sorted(anomalies),
            'rare_permissions': rare_permissions,
            'anomaly_score': anomaly_score,
            'category_app_count': category_count,
            'threshold': threshold,
            'reasoning': reasoning,
        }

    def match_app_to_category(self, app_name: str) -> Optional[str]:
        """
        Attempt to match an app name to a category based on keyword heuristics.
        This is a fallback when Play Store package matching is unavailable.

        Args:
            app_name: The app name or APK filename stem.

        Returns:
            Category name if matched, None otherwise.
        """
        app_lower = app_name.lower()

        # Keyword-based category inference
        keyword_map = {
            'game': 'Games',
            'calculator': 'Tools',
            'bank': 'Finance',
            'wallet': 'Finance',
            'finance': 'Finance',
            'payment': 'Finance',
            'social': 'Social',
            'chat': 'Social',
            'messenger': 'Social',
            'music': 'Music & Audio',
            'player': 'Music & Audio',
            'audio': 'Music & Audio',
            'video': 'Video Players & Editors',
            'photo': 'Photography',
            'camera': 'Photography',
            'gallery': 'Photography',
            'map': 'Maps & Navigation',
            'navigation': 'Maps & Navigation',
            'food': 'Food & Drink',
            'recipe': 'Food & Drink',
            'health': 'Health & Fitness',
            'fitness': 'Health & Fitness',
            'news': 'News & Magazines',
            'shopping': 'Shopping',
            'shop': 'Shopping',
            'travel': 'Travel & Local',
            'weather': 'Weather',
            'flashlight': 'Tools',
            'torch': 'Tools',
            'clock': 'Tools',
            'timer': 'Tools',
            'alarm': 'Tools',
            'note': 'Productivity',
            'productivity': 'Productivity',
            'email': 'Communication',
            'mail': 'Communication',
            'browser': 'Communication',
            'vpn': 'Tools',
            'proxy': 'Tools',
            'password': 'Tools',
            'scanner': 'Tools',
            'qr': 'Tools',
            'barcode': 'Tools',
            'education': 'Education',
            'learn': 'Education',
            'dictionary': 'Books & Reference',
            'book': 'Books & Reference',
            'reader': 'Books & Reference',
        }

        for keyword, category in keyword_map.items():
            if keyword in app_lower:
                return category

        return None

    def get_top_categories(self, n: int = 10) -> List[Tuple[str, int]]:
        """Get top N categories by app count."""
        sorted_cats = sorted(
            self._category_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return [(cat, count) for cat, count in sorted_cats[:n]]

    def infer_category_from_rag_hits(self, app_hits: List[Dict]) -> Optional[Tuple[str, float]]:
        """
        Infer app category by majority vote from RAG similar-app results.

        Uses the 'category' metadata from ChromaDB app_examples hits.
        If metadata doesn't have category, falls back to the hit's document text.

        Args:
            app_hits: List of result dicts from search_collection('app_examples').

        Returns:
            Tuple of (best_category, confidence) where confidence is the fraction
            of hits that voted for that category. Returns None if no hits or no category found.
        """
        if not app_hits:
            return None

        category_votes: Dict[str, int] = defaultdict(int)
        total_with_category = 0

        for hit in app_hits:
            # Try to get category from metadata first
            meta = hit.get('metadata', {}) or {}
            category = meta.get('category', '')

            # Fallback: try to extract from document text or id
            if not category:
                doc = hit.get('document', '') or ''
                # Common pattern in document: "AppName Category Description..."
                # The category is often the second word group
                parts = doc.split()
                if len(parts) > 1:
                    # If document starts with app id followed by category
                    category = meta.get('app_name', '')

            if category and category != 'Unknown' and category != 'Uncategorized':
                category_votes[category] += 1
                total_with_category += 1

        if not category_votes:
            return None

        # Find the category with the most votes
        best_category = max(category_votes, key=category_votes.get)
        confidence = category_votes[best_category] / total_with_category if total_with_category > 0 else 0.0

        return (best_category, confidence)

    def infer_category_from_permissions(
        self,
        app_permissions: List[str]
    ) -> Optional[Tuple[str, float]]:
        """
        Infer the most likely category for an app based on its permission profile.

        Compares the app's permission set against each category's statistical
        distribution and computes a similarity score. This works for ANY app
        without needing keywords or external data — it's purely data-driven.

        Scoring considers:
        - Permission frequency: how common each permission is in the category
        - Coverage: what fraction of app permissions the category has data for
        - Category size penalty: small categories (<5 apps) get penalized to avoid
          false matches from statistical noise

        Args:
            app_permissions: List of permission names (short form like INTERNET, CAMERA).

        Returns:
            Tuple of (best_category_name, score) or None if no categories available.
        """
        perms = set(p.upper() for p in app_permissions)
        if not perms:
            return None

        best_category = None
        best_score = -1.0

        for category in self.categories:
            cat_count = self._category_counts.get(category, 0)
            freqs = self.get_permission_frequencies(category)
            if not freqs or cat_count == 0:
                continue

            # Compute score for this category
            total_freq = 0.0
            matched_count = 0
            for perm in perms:
                freq = freqs.get(perm, 0.0)
                total_freq += freq
                if freq > 0:
                    matched_count += 1

            avg_freq = total_freq / len(perms)

            # Coverage: how many of the app's permissions exist in this category
            coverage = matched_count / len(perms)

            # Penalty for small categories (statistical noise)
            # Categories with <5 apps get discounted
            size_penalty = min(1.0, cat_count / 5.0)

            # Penalty for unknown permissions (those not found in any category)
            # If many permissions are unknown to this category, it's a bad match
            unknown_penalty = 1.0
            for perm in perms:
                if perm not in freqs:
                    unknown_penalty *= 0.9  # 10% penalty per unknown perm

            # Final weighted score
            # avg_freq: how common the permissions are (higher = better match)
            # coverage: how many permissions matched (higher = better)
            # size_penalty: small categories get discounted
            # unknown_penalty: unknown permissions hurt the score
            final_score = (
                avg_freq * 0.5 +
                coverage * 0.3
            ) * size_penalty * unknown_penalty

            if final_score > best_score:
                best_score = final_score
                best_category = category

        if best_category is None or best_score <= 0.01:
            return None

        return (best_category, round(best_score, 3))


def load_apps_data(path: Path) -> List[Dict]:
    """Load and validate apps_normalized.json."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError('apps_normalized.json must contain a list of app records')

    return data


def print_stats_summary(stats: CategoryStats) -> None:
    """Print a summary of category statistics to stdout."""
    print(f'Categories with data: {len(stats.categories)}')
    print(f'Total apps across all categories: {sum(stats.app_count(c) for c in stats.categories)}')
    print()

    print('Top categories by app count:')
    for cat, count in stats.get_top_categories(10):
        print(f'  {cat}: {count} apps')
    print()

    # Show sample categories with their top permissions
    print('Sample permission frequencies per category:')
    for cat in stats.categories[:5]:
        freqs = stats.get_permission_frequencies(cat)
        common = sorted(freqs.items(), key=lambda x: -x[1])[:5]
        print(f'\n  {cat} ({stats.app_count(cat)} apps):')
        for perm, freq in common:
            print(f'    {perm}: {freq*100:.0f}%')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compute category-wise permission statistics for anomaly detection.'
    )
    parser.add_argument(
        '--apps-data', default='data/apps_normalized.json',
        help='Path to apps_normalized.json'
    )
    parser.add_argument(
        '--summarize', action='store_true',
        help='Print summary statistics and exit'
    )
    parser.add_argument(
        '--category', default='',
        help='Show stats for a specific category'
    )
    parser.add_argument(
        '--test-permissions', nargs='*', default=[],
        help='Test anomaly detection with a list of permissions'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.05,
        help='Anomaly threshold (default: 0.05 = 5%%)'
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    apps = load_apps_data(Path(args.apps_data))
    stats = CategoryStats(apps)

    if args.summarize:
        print_stats_summary(stats)
    elif args.category:
        if args.test_permissions:
            result = stats.find_anomalies(
                args.category,
                args.test_permissions,
                threshold=args.threshold
            )
            print(json.dumps(result, indent=2))
        else:
            freqs = stats.get_permission_frequencies(args.category)
            expected = stats.get_expected_permissions(args.category, threshold=0.1)
            print(f'Category: {args.category} ({stats.app_count(args.category)} apps)')
            print(f'\nExpected permissions (≥10% frequency):')
            for perm in expected:
                pct = freqs.get(perm, 0) * 100
                print(f'  {perm}: {pct:.0f}%')
            print(f'\nAll permission frequencies:')
            for perm, freq in sorted(freqs.items(), key=lambda x: -x[1]):
                print(f'  {perm}: {freq*100:.0f}%')
    else:
        print_stats_summary(stats)