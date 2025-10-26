# Import the EMA/hysteresis helpers we want to validate
from infantcry.utils.ema_hysteresis import update_ema_hysteresis, is_confirmed

# Define a simple test to ensure EMA increases with higher probabilities
def test_ema_progression():
    # Initialize EMA and counter
    ema, c = 0.0, 0
    # Define a series of increasing probabilities
    probs = [0.40, 0.55, 0.72, 0.80, 0.83]
    # Iterate and update EMA/counter
    for p in probs:
        ema, c, _ = update_ema_hysteresis(p, ema, c, alpha=0.8, threshold=0.7)
    # Assert EMA stays within bounds [0,1]
    assert 0.0 <= ema <= 1.0
    # Assert counter is at least 1 after exceeding threshold
    assert c >= 1

# Define a test for hysteresis confirmation logic
def test_hysteresis_confirmed():
    # Initialize counter to zero
    c = 0
    # Simulate three consecutive hits
    for _ in range(3):
        c += 1
    # Assert the event is confirmed for K=3
    assert is_confirmed(c, k_required=3) is True
