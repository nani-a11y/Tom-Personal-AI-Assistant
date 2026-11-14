"""Unit tests for routine privacy controls, sensitive pattern screening, and log sanitization."""

from __future__ import annotations

import unittest

from openjarvis.routines.privacy import is_sensitive_activity, sanitize_routine_log


class TestRoutinePrivacy(unittest.TestCase):
    """Tests for privacy boundaries and sensitive activity screening."""

    def test_sensitive_medical_activities_detected(self) -> None:
        self.assertTrue(is_sensitive_activity("Chemotherapy session at general hospital"))
        self.assertTrue(is_sensitive_activity("Appointment with psychiatrist"))
        self.assertTrue(is_sensitive_activity("Weekly psychotherapy with therapist"))
        self.assertTrue(is_sensitive_activity("Dialysis treatment appointment"))
        self.assertTrue(is_sensitive_activity("Substance rehab support group"))

    def test_sensitive_religious_activities_detected(self) -> None:
        self.assertTrue(is_sensitive_activity("Sunday church mass service"))
        self.assertTrue(is_sensitive_activity("Synagogue shabbat prayer"))
        self.assertTrue(is_sensitive_activity("Friday mosque namaz gathering"))
        self.assertTrue(is_sensitive_activity("Temple puja ceremony"))

    def test_sensitive_political_activities_detected(self) -> None:
        self.assertTrue(is_sensitive_activity("Political rally at town square"))
        self.assertTrue(is_sensitive_activity("Partisan election campaign protest"))
        self.assertTrue(is_sensitive_activity("Voting booth visit"))

    def test_sensitive_intimate_personal_activities_detected(self) -> None:
        self.assertTrue(is_sensitive_activity("Tinder date at coffee shop"))
        self.assertTrue(is_sensitive_activity("Dating meetup"))
        self.assertTrue(is_sensitive_activity("Fertility clinic consultation"))

    def test_sensitive_financial_distress_detected(self) -> None:
        self.assertTrue(is_sensitive_activity("Meeting with debt collector"))
        self.assertTrue(is_sensitive_activity("Bankruptcy hearing"))
        self.assertTrue(is_sensitive_activity("Eviction notice response"))

    def test_non_sensitive_work_activities_accepted(self) -> None:
        self.assertFalse(is_sensitive_activity("Team standup meeting"))
        self.assertFalse(is_sensitive_activity("Lecture on Operating Systems at Parul University"))
        self.assertFalse(is_sensitive_activity("Quarterly project roadmap review"))
        self.assertFalse(is_sensitive_activity("Client demo for software release"))
        self.assertFalse(is_sensitive_activity("Gym workout session"))

    def test_log_sanitization(self) -> None:
        raw_log = "User meeting at 1234 Elm Street, password='secret_password_123' for project"
        sanitized = sanitize_routine_log(raw_log)
        self.assertNotIn("secret_password_123", sanitized)
        self.assertNotIn("1234 Elm Street", sanitized)
        self.assertIn("[CREDENTIAL_REDACTED]", sanitized)
        self.assertIn("[ADDRESS_REDACTED]", sanitized)


if __name__ == "__main__":
    unittest.main()
