import unittest

from occ_distill.evaluation.batching import select_batch


class BatchingTests(unittest.TestCase):
    def test_long_prompt_separates_without_losing_requests(self):
        requests = [(range(39000), 2048, "long")] + [(range(7000), 2048, i) for i in range(18)]
        selected, deferred = select_batch(requests, 64, 786432)
        self.assertEqual([r[2] for r in selected], ["long"])
        next_batch, remaining = select_batch(deferred, 64, 786432)
        self.assertEqual(len(next_batch), 18)
        self.assertEqual(remaining, [])
        self.assertEqual(selected + next_batch, requests)
        padded_work = len(selected) * 39000 + len(next_batch) * 7000
        self.assertLess(padded_work, len(requests) * 39000 / 4)

    def test_oldest_request_always_runs(self):
        requests = [(range(3000), 128, i) for i in range(8)]
        selected, deferred = select_batch(requests, 3, 786432)
        self.assertEqual(selected, requests[:3])
        self.assertEqual(deferred, requests[3:])

    def test_budget_includes_generation_allowance(self):
        requests = [(range(3000), 1000, 0), (range(3000), 5000, 1), (range(3000), 1000, 2)]
        selected, deferred = select_batch(requests, 64, 12000)
        self.assertEqual([r[2] for r in selected], [0, 2])
        self.assertEqual([r[2] for r in deferred], [1])
        self.assertLessEqual(len(selected) * max(len(r[0]) + r[1] for r in selected), 12000)


if __name__ == "__main__":
    unittest.main()
