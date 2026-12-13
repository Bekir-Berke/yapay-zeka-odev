"""Tohum sabitlemenin gerçekten aynı sonucu verdiğini doğrular."""
import numpy as np
import torch

from src.common.config import SEED, set_seed
from src.m1_signal.models import make_rf


def test_set_seed_numpy_and_torch():
    set_seed()
    a_np, a_t = np.random.rand(5), torch.randn(5)
    set_seed()
    b_np, b_t = np.random.rand(5), torch.randn(5)
    assert np.array_equal(a_np, b_np)
    assert torch.equal(a_t, b_t)


def test_random_forest_is_deterministic():
    rng = np.random.default_rng(SEED)
    X, y = rng.normal(size=(300, 6)), rng.integers(0, 4, size=300)
    a = make_rf(max_depth=5).fit(X, y)
    b = make_rf(max_depth=5).fit(X, y)
    # Ağaçlar birebir aynı olmalı.
    assert all(np.array_equal(t1.tree_.threshold, t2.tree_.threshold)
               for t1, t2 in zip(a.estimators_, b.estimators_))
    assert np.array_equal(a.predict(X), b.predict(X))
    # n_jobs=-1 ile ağaç olasılıkları paralel toplanır; toplama sırası değişebildiği
    # için olasılıklarda ~1e-16 düzeyinde kayan nokta farkı olabilir.
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), rtol=0, atol=1e-12)
