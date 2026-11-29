import unittest
from aicrypto.features import build_registry, vectorize, mutate_candidates

class FeatureTests(unittest.TestCase):
    def test_registry_starts_with_3000_specs(self):
        registry=build_registry(3000)
        self.assertEqual(len(registry),3000)
        self.assertEqual(len({x["id"] for x in registry}),3000)

    def test_mutation_generations_produce_distinct_candidates(self):
        registry=build_registry(3000)
        first=mutate_candidates(registry,10,generation=0)
        second=mutate_candidates(registry,10,generation=1)
        self.assertNotEqual([x["id"] for x in first],[x["id"] for x in second])

    def test_vector_has_expected_length_and_finite_values(self):
        candles=[]
        for i in range(120):
            close=100+i*.1
            candles.append({"ts":i,"open":close-.05,"high":close+.2,"low":close-.2,
                            "close":close,"volume":1000+i})
        values=vectorize(candles,build_registry(3000))
        self.assertEqual(values.shape,(3000,))
        self.assertTrue(all(map(lambda x: abs(float(x))<1e20,values)))

if __name__=="__main__":unittest.main()
