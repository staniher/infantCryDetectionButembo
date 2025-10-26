# Import typing for type hints
from typing import Tuple

# Define a function that updates EMA and hysteresis counter given the new probability
def update_ema_hysteresis(
    prob: float,             # Current raw probability p_t from the model
    ema_prev: float,         # Previous EMA value EMA_{t-1}
    counter_prev: int,       # Previous hysteresis counter K_{t-1}
    alpha: float = 0.8,      # EMA smoothing factor (0<alpha<=1)
    threshold: float = 0.7   # Decision threshold for cry detection
) -> Tuple[float, int, bool]:
    # Compute the new EMA value as an exponential moving average
    ema = alpha * prob + (1.0 - alpha) * ema_prev
    # If EMA is above threshold, increment the hysteresis counter
    if ema >= threshold:
        # Increase the counter by one when condition is met
        counter = counter_prev + 1
    else:
        # Reset counter when condition is not met
        counter = 0
    # A detection is 'true' for this step if EMA crosses threshold (useful for edge cases)
    detected = ema >= threshold
    # Return the updated EMA, updated counter, and the detection flag
    return ema, counter, detected

# Define a helper function to check if we have reached a confirmed event
def is_confirmed(counter: int, k_required: int = 3) -> bool:
    # Return True if the counter has reached or exceeded the required consecutive hits
    return counter >= k_required
