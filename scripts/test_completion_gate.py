import copy
import unittest

from completion_gate import validate, transition, review_history


def ledger(state="in_progress", result="pending", evidence=None):
    return {"schema": 1, "backlog": [], "active": {
        "id": "T1", "goal": "Test behavior", "status": state,
        "revision": "a" * 40, "snapshot": "b" * 64, "blocker": None,
        "criteria": [{"id": "C1", "requirement": "Actual behavior",
                      "status": result, "evidence": evidence or []}],
    }}


class CompletionGateTests(unittest.TestCase):
    def test_idle_only_when_not_ready(self):
        data = {"schema": 1, "backlog": [], "active": None}
        self.assertEqual(validate(data), [])
        self.assertTrue(validate(data, True))

    def test_pending_or_implemented_cannot_pass(self):
        self.assertTrue(validate(ledger("implemented"), True))
        self.assertTrue(validate(ledger("verified"), True))
        self.assertTrue(validate(ledger("verified", "failed"), True))

    def test_pass_requires_evidence_and_identity(self):
        self.assertTrue(validate(ledger("verified", "passed"), True))
        data = ledger("verified", "passed", ["test: exit 0"])
        self.assertEqual(validate(data, True), [])
        data["active"]["snapshot"] = None
        self.assertTrue(validate(data, True))

    def test_no_silent_scope_reduction_or_replacement(self):
        before = ledger()
        after = copy.deepcopy(before)
        after["active"]["criteria"][0]["requirement"] = "Weaker"
        self.assertTrue(transition(before, after))
        after = copy.deepcopy(before)
        after["active"]["id"] = "T2"
        self.assertTrue(transition(before, after))
        after["active"]["scope_change"] = "User explicitly approved revised scope"
        self.assertEqual(transition(before, after), [])
        self.assertTrue(transition(before, {"active": None}))
        self.assertEqual(transition(ledger("verified", "passed", ["test"]), after, integrated=True), [])

    def test_history_rejects_removed_criterion_even_if_final_snapshot_passes(self):
        idle = {"schema": 1, "active": None, "backlog": []}
        initial = ledger()
        final = ledger("verified", "passed", ["test"])
        final["active"]["criteria"][0]["requirement"] = "Weaker"
        self.assertTrue(review_history(idle, [initial, final])[0])
        self.assertTrue(review_history(idle, [final])[0])
        complete = ledger("verified", "passed", ["test"])
        self.assertEqual(review_history(idle, [initial, complete]), ([], [0]))
        next_task = ledger()
        next_task["active"]["id"] = "T2"
        self.assertTrue(review_history(idle, [initial, complete, next_task])[0])
        self.assertEqual(review_history(complete, [next_task]), ([], [0]))

    def test_scope_approval_cannot_be_reused(self):
        before = ledger()
        before["active"]["scope_change"] = "Old approval"
        after = copy.deepcopy(before)
        after["active"]["criteria"][0]["requirement"] = "Different requirement"
        self.assertTrue(transition(before, after))

    def test_blocker_and_duplicate_ids(self):
        self.assertTrue(validate(ledger("blocked")))
        data = ledger()
        data["active"]["criteria"] *= 2
        self.assertTrue(validate(data))


if __name__ == "__main__":
    unittest.main()
